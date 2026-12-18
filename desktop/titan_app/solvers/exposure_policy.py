"""Optional exposure control for paired L3 steering images using one open reference.

Freeze the count rate from the all-off, sample-out baseline. Reusing that rate
on each lens branch makes the schedule reproducible from the saved pixels.
Only downstream steering and small gun deflections with C1 and C2 off share
approximately the same transmitted current. Never infer the source rate from
a steered image that could have moved off the camera.
"""

from dataclasses import replace
from math import isfinite

import numpy as np

from titan_app.calibration.calibration_plan import C1, C2, GUN, OPTICS, STEER


# At one million sampled rays the additional Poisson variance of the count
# fraction at 50 million counts is about 2% of the finite-ray variance for a
# small region. This is a target for the open beam, not a measured dose.
TARGET_COUNTS = 50_000_000
MAX_COUNTS = 1_000_000_000
EXPOSURES_MS = (.2, .4, .8, 1.)


def reference_rate(image, origin, shape, exposure_ms):
    """Return counts/ms or None for a weak, saturated or edge-touching reference."""
    a = np.asarray(image)
    origin, shape = np.asarray(origin), np.asarray(shape)
    if (a.ndim != 2 or a.dtype != np.uint32 or origin.shape != (2,) or shape.shape != (2,)
            or origin.dtype.kind not in "iu" or shape.dtype.kind not in "iu"
            or np.any(shape != 4096) or np.any(origin < 0) or np.any(origin > shape)
            or np.any(origin + a.shape > shape) or not isfinite(exposure_ms) or exposure_ms <= 0.):
        raise ValueError("Expected a native camera crop and a positive, finite exposure.")
    total = int(a.sum(dtype=np.uint64))
    if total < 4096 or a.max() == np.iinfo(np.uint32).max:
        return None
    # Test the observed boundary in full-frame coordinates. This works for
    # both a dense frame with zero margins and a tight nonzero archive crop.
    for i in (0, 1):
        occupied = np.flatnonzero(np.any(a, axis=1 - i)) + origin[i]
        if occupied[0] < 4 or occupied[-1] >= shape[i] - 4:
            return None
    return total / exposure_ms


def _paired(first, second, mixed=False):
    cmd = first.commands
    if (first.group not in (*STEER, GUN, *OPTICS, "holdout") or first.sign != 1
            or first.mode in ("current", "open", "split", "grating", "projection")
            or cmd.specimen or cmd.ht_volts or (cmd.binning != 1 and not mixed) or cmd.exposure_ms != .2
            or cmd.lenses[C1] or cmd.lenses[C2] or not any(any(v) for v in cmd.deflectors.values())):
        return False
    reversed_drives = {name: (-x, -y) for name, (x, y) in cmd.deflectors.items()}
    return second == replace(first, sign=-1, commands=replace(cmd, deflectors=reversed_drives))


def adapt_steps(steps, rate, *, mixed=False):
    """Set one exposure per complete +/- pair, preserving all other commands."""
    steps = list(steps)
    if rate is None:
        return steps
    if not isfinite(rate) or rate <= 0:
        raise ValueError("Expected a positive open-beam count rate or None.")
    ms = next((t for t in EXPOSURES_MS if rate * t >= TARGET_COUNTS), EXPOSURES_MS[-1])
    # Keep the default 0.2 ms whenever already bright enough. Only shorten
    # when the projected total approaches a quarter of the uint32 range.
    if ms * rate >= MAX_COUNTS:
        ms = next((t for t in (.1, .05, .02) if rate * t < MAX_COUNTS), None)
    for i in range(len(steps) - 1):
        if _paired(steps[i], steps[i + 1], mixed):
            if ms is None:
                raise ValueError("Open beam too bright even at the shortest automatic exposure.")
            for j in (i, i + 1):
                steps[j] = replace(steps[j], commands=replace(steps[j].commands, exposure_ms=ms))
    return steps
