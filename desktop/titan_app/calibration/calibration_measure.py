"""Image-only sensor reduction shared by the L2/L3 solvers."""

from dataclasses import dataclass, asdict
from pathlib import Path
import json

import numpy as np

from titan_app.solvers.l1_measure import measure
from titan_app.titan import Commands
from titan_app.calibration.calibration_plan import GUN


@dataclass
class Sample:
    group: str
    mode: str
    cmd: Commands
    branch: int
    y: np.ndarray
    sigma: np.ndarray
    even: np.ndarray | None
    current: float


def _size(path, px):
    """RMS radius rescaled to the radius of a uniform disk, in micrometres."""
    with np.load(path, allow_pickle=False) as data:
        a = data["image"]
    var = 0.
    for j in range(2):
        p = a.sum(axis=j).astype(float)
        p /= p.sum()
        x = np.arange(len(p))
        var += p @ ((x - p @ x)**2)
    return px * np.sqrt(max(2.*(var - 1/6), 0.))


def read_archive(folder, level, protocol):
    folder = Path(folder)
    m = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
    recovered = bool(m.get("steering_retries"))
    if (not m["complete"] or m["level"] != level or not m["frames"] or len(m["frames"]) != m["planned"]
            or (not recovered and m["acquisitions"] != m["start"] + len(m["frames"]))
            or (m["limit"] is not None and m["acquisitions"] > m["limit"])):
        raise ValueError("Unexpected level, incomplete series or inconsistent counter.")
    initial = Commands(**m["frames"][0]["commands"])
    steps = protocol(initial)
    if level == "L2" and (m.get("reduced_c3") or m.get("version") == 2):
        from titan_app.calibration.calibration_plan import l2_plan
        anchors = m.get("version") != 2 or len(steps) == m["planned"]
        steps = l2_plan(initial, anchors=anchors, reduced_c3=m.get("reduced_c3", False))
    missing = set()
    if recovered and level == "L3":
        from titan_app.imaging.image_reduction import _unmatched
        from titan_app.solvers.l1_review import validate_archive
        from titan_app.solvers.steering_retry import _scaled
        validate_archive(m, m)
        if m["requested"] != len(steps):
            raise ValueError("Unexpected L3 command count.")
        missing = _unmatched(m)
        steps = [_scaled(steps[f.get("plan_index", i)-1], f.get("drive_scale", 1.))
                 for i, f in enumerate(m["frames"], 1)]
    elif recovered:
        from titan_app.solvers.steering_retry import replay_steps
        steps = replay_steps(steps, m)
    if level == "L3" and len(steps) != m["planned"] and m.get("version") == 2:
        from titan_app.solvers.l3_solver import l3_plan
        steps = l3_plan(initial, anchors=False)
    reduced, pairs, singles = [], [], []
    for i, (s, r) in enumerate(zip(steps, m["frames"], strict=True), 1):
        expected = json.loads(json.dumps(asdict(s)))
        if ((not recovered and r["count"] != m["start"] + i) or r["file"] != f"{i:03}.npz"
                or any(r.get(k) != v for k, v in expected.items())):
            raise ValueError(f"Unexpected {level} commands at image {i}.")
        path = folder / r["file"]
        xy, noise, count, fraction = measure(path, r)
        radius = _size(path, r["pixel_size_m"]*1e6)
        current = r["beam_current_A"]
        reduced.append(dict(index=i, group=s.group, mode=s.mode, sign=s.sign, branch=s.branch,
                            x_um=xy[0], y_um=xy[1], radius_um=radius, counts=count,
                            fraction=fraction, beam_current_A=current))
        if i in missing:
            reduced[-1]["rejected"] = "No matching lens approach at this drive"
            continue
        if s.group == "baseline":
            continue
        y = np.r_[xy, radius]
        sd = np.r_[noise, np.mean(noise)]
        if s.mode == "current":
            singles.append(Sample(s.group, s.mode, s.commands, s.branch, y, sd, np.zeros(2), current))
        elif s.sign == 1:
            first, value, error = s, y, sd
        else:
            odd = (value - y) / 2
            even = (value + y) / 2
            odd[2] = even[2]
            spread = np.hypot(error, sd)/2
            if odd[2] < 1.25 * r["pixel_size_m"]*1e6 or min(np.min(error), np.min(sd)) < .005:
                spread = np.hypot(spread, [8., 8., 14.])
            # Allow for the finite map approximation and sampling near pixel edges.
            floor = .22 + .00010 * np.linalg.norm(odd[:2])
            spread[:2] = np.hypot(spread[:2], floor)
            # For a uniform disk the radius standard error is R/sqrt(3N).
            # Pixel quantization dominates over sampling for small spots.
            floor = .36 + .00055 * odd[2] + 4000 / max(odd[2], 25.)**2
            spread[2] = np.hypot(1.155 * spread[2], floor)
            if any(s.commands.deflectors[GUN]):
                spread[2] = max(spread[2], .55 + .001 * odd[2])
            pairs.append(Sample(first.group, first.mode, first.commands, first.branch,
                                odd, spread, even[:2], current))
    if recovered and level == "L3" and (len(singles) < 3 or singles[0].branch):
        singles = []
    return m, reduced, pairs, singles
