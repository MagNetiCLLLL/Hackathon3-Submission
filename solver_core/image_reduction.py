"""Reduce camera counts to features. Metadata describing flux and dose is never consumed."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

from .calibration_fit import check_stop
from .calibration_measure import Sample
from .calibration_plan import Exposure, GUN
from .image_condenser import measure_image
from .image_series import scaled, SCALES
from .image_diffraction import diffraction_measure, diffraction_steps
from .l3_compact import single_steering, steering_plan
from .l1_review import validate_archive
from .column_types import Commands


def _cmd(record):
    c = record["commands"].copy()
    c["deflectors"] = {n: tuple(v) for n, v in c["deflectors"].items()}
    return Commands(**c)


def load_crop(folder, record, i):
    if record["file"] != f"{i:03}.npz":
        raise ValueError(f"Invalid frame name at {i}.")
    path = folder / record["file"]
    if sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"Checksum failed for image {i}.")
    with np.load(path, allow_pickle=False) as f:
        a, o, shape = f["image"], f["origin"], f["shape"]
    if (
        a.dtype != np.uint32
        or a.ndim != 2
        or o.shape != (2,)
        or shape.shape != (2,)
        or np.any(o < 0)
        or np.any(o + a.shape > shape)
        or not np.all(shape == 4096 // record["commands"]["binning"])
    ):
        raise ValueError(f"Invalid camera crop at frame {i}.")
    return a, o, shape


def _center(image, origin, shape, pitch):
    if not image.sum():
        return np.zeros(2)
    y, x = [
        a @ (np.arange(len(a)) + 0.5) / a.sum()
        for a in (image.sum(axis=1, dtype=float), image.sum(axis=0, dtype=float))
    ]
    return (np.array([x, y]) + origin[::-1] - shape[::-1] / 2) * [pitch, -pitch]


def _pair(first, second):
    r, t = first, second
    even = (r.y + t.y) / 2
    y = (r.y - t.y) / 2
    y[2] = even[2]
    sigma = np.hypot(r.sigma, t.sigma) / 2
    return _weighted(r, y, sigma, even[:2])


def _weighted(r, y, sigma, even):
    # A large-dose image still has a finite ray sample and a polynomial-map error.
    # The free column uses numerical pupil quadrature instead of the camera map.
    xy_floor = 0.055 + 0.00003 * np.linalg.norm(y[:2])
    rim_floor = 0.085 + 0.00020 * y[2]
    if any(r.cmd.deflectors[GUN]):
        xy_floor = max(0.17, xy_floor)
        rim_floor = max(0.18, 0.00045 * y[2])
    if y[2] < 1.2 * 14 * r.cmd.binning:
        sigma = np.hypot(sigma, [7.0, 7.0, 12.0])
    return replace(r, y=y, even=even, sigma=np.hypot(sigma, [xy_floor, xy_floor, rim_floor]))


def read_images(folder, stop=None, *, metadata=None, plan=None):
    from .pupil_image import measure_pupil

    folder = Path(folder)
    m = metadata if metadata is not None else json.loads((folder / "experiment.json").read_bytes())
    validate_archive(m, m)
    if m["version"] != 4 or m["level"] != "L3" or not m["frames"]:
        raise ValueError("Expected a complete image-only L3 archive.")
    defaults = _cmd(m["frames"][0])
    expected = steering_plan(defaults, m) if plan is None else list(plan)
    if plan is not None and len(expected) != len(m["frames"]):
        raise ValueError("Archive does not match the explicit acquisition plan.")

    def follows(group):
        return len(m["frames"]) > len(expected) and m["frames"][len(expected)]["group"] == group

    if follows("diffraction"):
        expected.extend(diffraction_steps(defaults))
    if follows("radius"):
        from .image_radius import radius_steps

        expected.extend(radius_steps(defaults))
    # Never trust a serialized reference value. Reconstruct it from verified
    # image files even when the same archive is fitted again in the GUI.
    m = dict(m)
    m.pop("_open_reference", None)
    pupil = []
    if plan is None and follows("open_pupil"):
        from .aperture_update import open_steps
        if len(expected) != 266 or not m.get("compact"):
            raise ValueError("Misplaced open pupil block.")
        expected.extend(open_steps(defaults))
    if len(m["frames"]) < len(expected):
        raise ValueError("Truncated acquisition plan.")
    measured, pairs, singles, diffraction = [], [], [], []
    pending = None
    reduced = set()
    retried = set()
    for event in m.get("retries", []):
        first = event["first"]
        retried.add(first)
        if (first < len(m["frames"]) and m["frames"][first - 1]["sign"] == 1
                and m["frames"][first]["sign"] == -1):
            retried.add(first + 1)
    for i, f in enumerate(m["frames"], 1):
        check_stop(stop)
        cmd = _cmd(f)
        step = Exposure(f["group"], f["mode"], f["sign"], cmd, f["branch"])
        scale = f.get("drive_scale", 1.)
        if scale not in SCALES or f.get("normalisation", step.branch) != step.branch:
            raise ValueError(f"Unexpected drive or lens approach at {i}.")
        if scale != 1.:
            key = (step.group, step.mode, tuple(sorted(cmd.lenses.items())), tuple(sorted(cmd.deflectors.items())))
            if i not in retried and not (step.branch < 0 and key in reduced):
                raise ValueError(f"Missing recovery event at {i}.")
            if step.branch > 0:
                reduced.add(key)
        if i <= len(expected):
            if step != scaled(expected[i - 1], scale):
                raise ValueError(f"Unexpected base command at {i}.")
        elif f["group"] not in ("adaptive", "zoom"):
            raise ValueError(f"Unexpected refinement group at {i}.")
        a, o, shape = load_crop(folder, f, i)
        xy = _center(a, o, shape, 14 * cmd.binning)
        info = dict(
            index=i,
            group=step.group,
            mode=step.mode,
            sign=step.sign,
            branch=step.branch,
            x_um=float(xy[0]),
            y_um=float(xy[1]),
            counts=int(a.sum()),
            radius_um=0.0,
        )
        measured.append(info)
        if step.group == "open_pupil" and plan is None:
            from .aperture_update import crop32
            try:
                pupil.append(crop32(a, o, shape))
            except ValueError:
                pupil.append(None)
            continue
        if step.group == "baseline":
            continue
        if step.mode == "current":
            if np.any(o <= 0) or np.any(o + a.shape >= shape):
                raise ValueError("The illumination probe is clipped.")
            s = measure_image(cmd, step.branch, a)
            info.update(radius_um=float(s.radius_um))
            singles.append(s)
            continue
        if step.group == "radius":
            from .image_radius import radius_measure

            obs = radius_measure(cmd, step.branch, a, o, shape)
            if obs is not None:
                info.update(radius_um=float(obs.y[2]))
                pairs.append(obs)
            else:
                info.update(rejected="No reliable centred pupil")
            continue
        if step.group == "diffraction":
            spot = diffraction_measure(cmd, step.branch, a, o, shape)
            if spot is not None:
                info.update(satellite_um=float(spot.y[2]))
            else:
                info.update(rejected="Missing or clipped diffraction orders")
            diffraction.append(spot)
            continue
        try:
            y, sd = measure_pupil(a, o, shape, cmd.binning)
            info.update(x_um=float(y[0]), y_um=float(y[1]), radius_um=float(y[2]))
            sample = Sample(step.group, step.mode, cmd, step.branch, y, sd, np.zeros(2), 0.0)
        except ValueError as exc:
            if a.size and step.group not in ("adaptive", "zoom", "anchor", "holdout", "gun_sweep"):
                raise
            info.update(rejected=str(exc))
            sample = None
        if m.get("compact") and single_steering(step):
            if sample is not None:
                pairs.append(_weighted(sample, y, sd, None))
            continue
        if step.sign == 1 and pending is None:
            pending = (step, sample)
        elif step.sign == -1 and pending:
            first, initial = pending
            reverse = replace(cmd, deflectors={n: (-x, -y) for n, (x, y) in cmd.deflectors.items()})
            if first != replace(step, sign=1, commands=reverse):
                raise ValueError(f"Unmatched steering pair at frame {i}.")
            if sample and initial:
                pairs.append(_pair(initial, sample))
            pending = None
        else:
            raise ValueError(f"Bad steering order at frame {i}.")
    if pending or len(diffraction) % 2:
        raise ValueError("Missing member of a response pair.")

    # Discard both directions when one half is unusable. Keep diagnostics for all images.
    def key(r):
        return (r.group, r.mode, tuple(sorted(r.cmd.lenses.items())), tuple(sorted(r.cmd.deflectors.items())))

    both = {key(r) for r in pairs if r.branch > 0} & {key(r) for r in pairs if r.branch < 0}
    pairs = [r for r in pairs if r.branch == 0 or r.group == "holdout" or key(r) in both]
    for a, b in zip(diffraction[::2], diffraction[1::2]):
        if a is not None and b is not None:
            pairs.extend([a, b])
    if pupil:
        from .pupil_reference import solve as solve_reference
        if any(frame is None for frame in pupil):
            m["_open_reference"] = dict(usable=False, reason="Clipped open pupil")
        else:
            m["_open_reference"] = solve_reference(np.stack(pupil), m["nominal"])
    return m, measured, pairs, singles
