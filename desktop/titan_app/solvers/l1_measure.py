"""Recover signed steering responses from archived camera counts. No forward model here."""

from dataclasses import dataclass, asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from titan_app.solvers.l1_protocol import protocol
from titan_app.titan import Commands


@dataclass
class Response:
    group: str
    mode: str
    commands: Commands
    xy: np.ndarray
    sigma: np.ndarray
    even: np.ndarray
    counts: tuple


def marginal(counts):
    """Estimate a spot coordinate in pixels, correcting the pixel-centre bias of a uniform disc."""
    p = counts.astype(float) / counts.sum()
    x = np.arange(p.size, dtype=float) + .5
    center = float(p @ x)
    sd = float(np.sqrt(p @ (x - center)**2))
    radius = 2 * np.sqrt(max(sd**2 - 1 / 12, .1))
    # A projected ellipse has the same one-dimensional marginal as a disk.
    # Correct the COM only for pixel integration, retaining the measured first moment.
    bounds = np.arange(-1, len(x) + 2, dtype=float)
    def mass(c, r):
        u = np.clip((bounds - c) / r, -1., 1.)
        return np.diff((np.arcsin(u) + u * np.sqrt(1. - u**2)) / np.pi)
    if radius < 3. and p.size >= 3:
        fit = least_squares(lambda v: mass(*v) - np.pad(p, 1), [center, radius],
                            bounds=([center - .5, .2], [center + .5, 5.]))
        return fit.x[0], sd
    c, r = center, radius
    grid = bounds[:-1] + .5
    for _ in range(5):
        weights = mass(c, r)
        predicted = weights @ grid
        variance = weights @ (grid - predicted)**2
        c += center - predicted
        r = np.sqrt(max(.1, r*r + 4 * (sd*sd - variance)))
    return c, sd


def measure(path, record):
    """Verify the lossless crop and return physical x,y with camera y pointing upward."""
    if sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"Checksum failed for {path.name}.")
    with np.load(path, allow_pickle=False) as ar:
        image, origin, shape = ar["image"], ar["origin"], ar["shape"]
    counts = int(image.sum())
    if not counts or image.dtype != np.uint32 or image.ndim != 2:
        raise ValueError(f"Missing or invalid beam at {path.name}.")
    if np.any(origin <= 0) or np.any(origin + image.shape >= shape):
        raise ValueError(f"Potential detector clipping at {path.name}.")
    fraction = counts / record["electrons"]
    if not record["commands"]["specimen"] and not .98 < fraction < 1.02:
        raise ValueError(f"Open beam count loss at {path.name}.")
    px = record["pixel_size_m"] * 1e6
    if not np.all(shape == 4096 // record["commands"]["binning"]) or not np.allclose(shape * px, 4096 * 14):
        raise ValueError("Detector readback does not match the requested binning.")
    xx, sx = marginal(image.sum(axis=0))
    yy, sy = marginal(image.sum(axis=1))
    xy = (np.array([xx, yy]) + origin[::-1] - shape[::-1] / 2) * np.array([px, -px])
    # A large dose scales ray weights. It does not give unlimited independent samples.
    # The renderer can fall back to a smaller ray sample. Detect the resulting
    # count packets from pixels, without asking the challenge for its ray map.
    nonzero = image[image > 0].astype(float)
    packet = record["electrons"] / 8192
    packet_error = np.mean((np.rint(nonzero / packet) * packet - nonzero)**2 / nonzero)
    rays = 8192 if packet_error < 2.5 else 1_000_000
    sampling = px * np.array([sx, sy]) * np.sqrt(1. / min(rays, counts) + 1. / counts)
    return xy, sampling, counts, fraction


def read_run(folder, stop=None):
    folder = Path(folder)
    meta = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
    frames = meta["frames"]
    recovered = bool(meta.get("steering_retries"))
    if (meta["level"] != "L1" or not meta["complete"] or not frames or meta["start"] < 0 or
            len(frames) != meta["planned"] or (not recovered and meta["acquisitions"] != meta["start"] + len(frames))
            or (meta.get("limit") is not None and meta["acquisitions"] > meta["limit"])):
        raise ValueError("Incomplete or inconsistent L1 archive.")
    plan = protocol(Commands(**frames[0]["commands"]))
    if recovered:
        from titan_app.solvers.steering_retry import replay_steps
        plan = replay_steps(plan, meta)
    measurements, responses, positive = [], [], None
    for i, (step, row) in enumerate(zip(plan, frames, strict=True), 1):
        if stop is not None and stop.is_set():
            raise InterruptedError("L1 image analysis stopped.")
        expected = json.loads(json.dumps(asdict(step)))
        if ((not recovered and row["count"] != meta["start"] + i) or row["file"] != f"{i:03}.npz" or
                any(row[k] != v for k, v in expected.items())):
            raise ValueError(f"Unexpected commands or frame index at shot {i}.")
        xy, noise, counts, fraction = measure(folder / row["file"], row)
        measurements.append(dict(index=i, group=step.group, mode=step.mode, sign=step.sign,
                                 x_um=xy[0], y_um=xy[1], counts=counts, fraction=fraction))
        if step.group == "baseline":
            continue
        if step.sign == 1:
            positive = (step, xy, noise, counts)
        else:
            first, x1, s1, n1 = positive
            odd = (x1 - xy) / 2
            even = (x1 + xy) / 2
            sigma = np.hypot(s1, noise) / 2
            # A small model and pixel integration floor in micrometres, including off-axis effects.
            sigma = np.hypot(sigma, .20 + 7e-5 * np.linalg.norm(odd))
            responses.append(Response(first.group, first.mode, first.commands, odd, sigma, even, (n1, counts)))
            positive = None
    return meta, measurements, responses
