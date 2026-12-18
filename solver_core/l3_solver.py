"""L3 matched sweeps, direction normalization and hysteresis calibration."""

from .calibration_current import add_currents
from .calibration_fit import solve
from .calibration_measure import read_archive
from .calibration_plan import GUN, Plan


def l3_plan(defaults, *, anchors=True):
    p = Plan(defaults, branch=1)
    p.base()
    add_currents(p)
    for amp in (0.19, 0.48, 0.61):
        p.add(GUN, "amplitude", coils={GUN: (amp, 0.0)})
    p.isolated()
    if anchors:
        p.anchors()
    p.branch = -1
    p.isolated()
    if anchors:
        p.anchors()
    p.check()
    return p.steps


def _replay_stages(meta):
    """Reconstruct warm starts from camera blocks only, without loading old fits."""
    from .l1_review import validate_archive

    validate_archive(meta, meta)
    frames = meta["frames"]
    offset = 0
    for block in meta.get("rounds", []):
        index, count = block["start"], block["count"]
        if index != offset or count <= 0 or index + count > len(frames):
            raise ValueError("Invalid L3 acquisition block.")
        if frames[index]["group"] == "adaptive":
            yield dict(meta, frames=frames[:index], planned=index, acquisitions=frames[index-1]["count"],
                       retries=[e for e in meta.get("retries", []) if e["first"] <= index])
        offset += count
    if offset and offset != len(frames):
        raise ValueError("Truncated L3 acquisition block list.")
    yield meta


def fit(folder, team="Titan calibration", *, progress=None, stop=None, db=None):
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    meta = json.loads((Path(folder) / "experiment.json").read_bytes())
    if meta.get("version") == 4:
        from .image_condenser import solve_images
        from .image_reduction import read_images
        from .l3_finish import finish

        previous = None
        with TemporaryDirectory() as scratch:
            for stage in _replay_stages(meta):
                archive = read_images(folder, stop, metadata=stage)
                previous = solve(
                    folder if stage is meta else scratch,
                    archive,
                    team,
                    progress,
                    stop,
                    db,
                    upstream=solve_images,
                    warm=previous,
                )
        return finish(folder, archive, stop=stop, progress=progress)
    from .calibration_current import solve_currents

    archive = read_archive(folder, "L3", l3_plan)
    return solve(folder, archive, team, progress, stop, db, upstream=solve_currents)
