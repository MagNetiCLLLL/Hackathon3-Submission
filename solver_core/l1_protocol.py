"""L1 camera experiment. Only public controls and camera counts enter the archive."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from environment import RUNS
from .column_types import Commands

LENSES = ("diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2")
COILS = ("image_deflector_upper", "image_deflector_lower")
UP, LOW = "beam_deflector_upper", "beam_deflector_lower"
ILLUMINATION = 0.70
BINNING = 2
EXPOSURE_MS = 0.2


@dataclass(frozen=True)
class Shot:
    group: str
    mode: str
    sign: int
    commands: Commands


def protocol(defaults):
    """Calibrate each isolated element and reserve mixed settings for prediction."""
    rows = []
    def add(group, mode, powers, steering, signs=(1, -1), specimen=False):
        lenses = dict.fromkeys(defaults.lenses, 0.0) | {"c2_lens": ILLUMINATION} | powers
        if lenses.keys() != defaults.lenses.keys() or not steering.keys() <= defaults.deflectors.keys():
            raise ValueError("Unsupported L1 column layout.")
        for sign in signs:
            deflectors = {n: tuple(sign * v for v in steering.get(n, (0., 0.))) for n in defaults.deflectors}
            commands = Commands(lenses, deflectors, specimen, 0., EXPOSURE_MS, BINNING)
            rows.append(Shot(group, mode, sign, commands))

    # Keep the in/out pair for inspection only. Every calibration uses the open beam.
    add("baseline", "sample_in", {}, {}, (1,), True)
    add("baseline", "sample_out", {}, {}, (1,))
    shift = {UP: (10., 0.), LOW: (-10., 0.)}
    tilt = {LOW: (3., 0.)}
    add("baseline", "shift", {}, shift)
    add("baseline", "tilt", {}, tilt)
    for lens, settings in zip(LENSES, ((.4, .6, .82), (.45, .68, .90),
                                       (.45, .68, .90), (.82, 1.22, 1.56))):
        for setting in settings:
            add(lens, "shift", {lens: setting}, shift)
            add(lens, "tilt", {lens: setting}, tilt)
    for coil in COILS:
        for mode, powers in (("drift", {}), ("DL", {LENSES[0]: .58}),
                             ("IL", {LENSES[1]: .70}), ("P2", {LENSES[3]: 1.13})):
            add(coil, mode, powers, {coil: (5., 0.)})
    add("baseline", "return", {}, {}, (1,))
    # New axes and simultaneous components. Never use these frames in the fit.
    add("holdout", "DL_IL", {LENSES[0]: .38, LENSES[1]: .36},
        {UP: (0., 4.), LOW: (0., -3.), COILS[0]: (0., 1.)})
    add("holdout", "P1_P2", {LENSES[2]: .43, LENSES[3]: .71},
        {LOW: (0., 1.), COILS[1]: (0., -2.)})
    return rows


def write_json(path, obj):
    import time
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # On Windows a streaming reader may briefly hold the destination open.
    # Only retry publication of the completed file, never the camera call.
    for delay in (0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8):
        try:
            temp.replace(path)
            return
        except PermissionError:
            time.sleep(delay)
    temp.replace(path)


def collect(seed, budget=None, root=RUNS / "l1_solver"):
    """Open a fresh in-process session without requesting practice truth."""
    from titan import TitanSession

    if seed < 0:
        raise ValueError("A seed must be nonnegative.")
    session = TitanSession()
    try:
        design = session.open(seed, "L1")
        steps = protocol(design["defaults"])
        before = session.refresh_counter()
        before.require(len(steps))
        if budget is not None and before.used + len(steps) > budget:
            raise ValueError(f"Plan requires {len(steps)} frames, budget {budget}, used {before.used}.")
        limit = min((v for v in (before.limit, budget) if v is not None), default=None)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        folder = Path(root) / f"L1_s{seed}_{stamp}"
        folder.mkdir(parents=True, exist_ok=False)
        print("Archive", folder, flush=True)
        meta = dict(version=1, level="L1", seed=seed, start=before.used,
                    limit=limit, nominal=design["nominal"],
                    hidden=design["hidden"], planned=len(steps), frames=[], complete=False)
        for i, step in enumerate(steps, 1):
            frame = session.acquire(step.commands)
            if frame.commands != step.commands or frame.count != before.used + i:
                raise RuntimeError(f"Command or counter mismatch at frame {i}.")
            image = frame.shot["image"]
            # Lossless rectangular crop with the full detector coordinates recorded.
            occupied = [np.flatnonzero(np.any(image, axis=d)) for d in (1, 0)]
            (y, h), (x, w) = [(int(a[0]), int(a[-1] + 1)) if a.size else (0, 0) for a in occupied]
            crop = image[y:h, x:w].copy()
            filename = f"{i:03}.npz"
            np.savez_compressed(folder / filename, image=crop, origin=[y, x], shape=image.shape)
            record = dict(**asdict(step), file=filename, count=frame.count,
                          pixel_size_m=frame.shot["pixel_size_m"], electrons=frame.shot["electrons"],
                          beam_current_A=frame.shot["beam_current_A"],
                          sha256=sha256((folder / filename).read_bytes()).hexdigest())
            meta["frames"].append(record)
            meta["acquisitions"] = frame.count
            meta["complete"] = i == len(steps)
            write_json(folder / "experiment.json", meta)
            if i in (1, 2, len(steps)) or i % 6 == 0:
                print(f"{i}/{len(steps)}  {step.group} {step.mode}  {crop.shape}  {int(crop.sum())} counts", flush=True)
        return folder
    finally:
        session.close()
