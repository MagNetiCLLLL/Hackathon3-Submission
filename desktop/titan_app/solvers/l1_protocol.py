"""L1 camera experiment. Only public controls and camera counts enter the archive."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Event
from time import sleep
from uuid import uuid4

from titan_app.environment import HERE
from titan_app.titan import Commands, TitanSession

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
    """Publish a complete snapshot without repeating a camera request."""
    temp = path.with_name(f"{path.stem}.{uuid4().hex}.tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # A Windows reader can briefly prevent renaming an otherwise writable
    # file. Retry just the rename, keeping the last published JSON intact.
    for attempt in range(9):
        try:
            temp.replace(path)
            return
        except OSError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33):
                raise
            if attempt == 8:
                raise PermissionError(
                    f"Cannot replace {path}. Close any program holding the file open. "
                    f"The updated snapshot is saved at {temp}."
                ) from exc
            sleep(min(0.025 * 2**attempt, 0.4))


def collect(seed, budget=None, root=HERE / "runs" / "l1_solver"):
    """Open a fresh in-process session without requesting practice truth."""
    from titan_app.solvers.solver_api import Solution, acquire, log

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
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        folder = Path(root) / f"L1_s{seed}_{stamp}"
        folder.mkdir(parents=True, exist_ok=False)
        print("Archive", folder, flush=True)
        result = Solution(folder)
        acquire(session, result, log, Event(), budget=budget)
        if result.scan_note:
            print(result.scan_note, flush=True)
        return folder
    finally:
        session.close()
