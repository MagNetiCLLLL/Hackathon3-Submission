"""Repeat a practice camera schedule at 4K without copying old images or estimates."""

from hashlib import sha256
import json
from pathlib import Path

from titan_app.calibration.calibration_plan import Exposure
from titan_app.imaging.image_reduction import _cmd
from titan_app.solvers.l1_review import validate_archive


def repeat_schedule(camera, source):
    """Hold every drive, hysteresis branch, exposure and adaptive decision fixed."""
    raw = Path(source).read_bytes()
    base = json.loads(raw)
    validate_archive(base, base)
    m = camera.m
    if (base.get("version") != 4 or base["level"] != "L3" or not 1 <= base["seed"] <= 999
            or base.get("native_4k") or base.get("auto_exposure") or m.get("auto_exposure")
            or not m.get("native_4k") or m["frames"] or base["start"] != 1
            or any(base[k] != m[k] for k in ("seed", "level", "start", "nominal", "hidden"))
            or not all(base.get(k) and m.get(k) for k in ("compact", "refine_c2", "reduced_drive"))
            or len(base["frames"]) > camera.remaining):
        raise ValueError("Expected a matching, complete Compact practice schedule within the camera limit.")
    steps = [Exposure(f["group"], f["mode"], f["sign"], _cmd(f), f["branch"]) for f in base["frames"]]
    offset = 0
    for block in base["rounds"]:
        if block["start"] != offset or block["count"] <= 0:
            raise ValueError("Non-contiguous camera schedule.")
        offset += block["count"]
    if offset != len(steps):
        raise ValueError("Incomplete camera schedule.")
    # The historical gain sets the eight gun drive magnitudes for command validation only.
    m.update(schedule_sha256=sha256(raw).hexdigest(), gun_gain_prediction=base["gun_gain_prediction"])
    for block in base["rounds"]:
        start = block["start"]
        camera.capture(steps[start:start+block["count"]], block["name"])
    camera.finish()
