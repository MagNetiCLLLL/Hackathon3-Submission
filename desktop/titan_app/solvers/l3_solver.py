"""L3 matched sweeps, direction normalization and hysteresis calibration."""

from titan_app.calibration.calibration_current import add_currents
from titan_app.calibration.calibration_fit import solve
from titan_app.calibration.calibration_measure import read_archive
from titan_app.calibration.calibration_plan import GUN, Plan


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
    from titan_app.solvers.l1_review import validate_archive

    validate_archive(meta, meta)
    frames = meta["frames"]
    rounds = meta.get("rounds", [])
    events = meta.get("steering_retries", [])
    offset, first, used, cursor = 0, 1, meta["start"], 0
    for i, block in enumerate(rounds):
        index, count = block["start"], block["count"]
        requested = block.get("requested", count) if events else count
        if (index != offset or count < 0 or index + count > len(frames) or requested <= 0
                or events and (block.get("first", first) != first or block.get("before", used) != used)):
            raise ValueError("Invalid L3 acquisition block.")
        # A failed shot may have cost a camera count. An entirely skipped
        # adaptive round still had a warm start in the live fit.
        begin = cursor
        while cursor < len(events) and events[cursor]["first"] < first + requested:
            if events[cursor]["first"] + events[cursor]["size"] > first + requested:
                raise ValueError("Steering retry crosses L3 acquisition blocks.")
            cursor += 1
        retries = events[begin:cursor]
        if count + sum(e["size"] for e in retries if e["skipped"]) != requested:
            raise ValueError("Inconsistent retained L3 block size.")
        group = frames[index]["group"] if count else retries[0]["group"]
        if group == "adaptive":
            stage = dict(meta, frames=frames[:index], planned=index, acquisitions=used, rounds=rounds[:i])
            if "requested" in meta:
                stage["requested"] = first - 1
            if events:
                stage["steering_retries"] = events[:begin]
            yield stage
        offset += count
        used += count + sum(e["after"] - e["before"] for e in retries)
        first += requested
    if rounds and (offset != len(frames) or used != meta["acquisitions"] or cursor != len(events)):
        raise ValueError("Truncated L3 acquisition block list.")
    yield meta


def has_fit_data(archive):
    """A recovered scan needs illumination and at least one steering response."""
    if not archive[0].get("steering_retries"):
        return True
    _, _, rows, illumination = archive
    return bool(illumination) and any(row.group not in ("holdout", "radius", "diffraction") for row in rows)


def fit(folder, team="Titan calibration", *, progress=None, stop=None, db=None):
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    meta = json.loads((Path(folder) / "experiment.json").read_bytes())
    if meta.get("version") == 4:
        from titan_app.imaging.image_condenser import solve_images
        from titan_app.imaging.image_reduction import read_images
        from titan_app.solvers.l3_finish import finish

        if meta.get("steering_retries") and (meta.get("no_fit") or not meta["frames"]):
            return None
        previous = None
        with TemporaryDirectory() as scratch:
            for stage in _replay_stages(meta):
                archive = read_images(folder, stop, metadata=stage)
                if not has_fit_data(archive):
                    return None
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
        result = finish(folder, archive, stop=stop, progress=progress)
        if meta.get("refine_c2"):
            from titan_app.calibration.c2_refinement import finalize

            fold = meta.get("offline_c2_fold")
            if fold is not None and (not meta.get("offline_only") or fold != meta["seed"] or not 0 <= fold < 1000):
                raise ValueError("An excluded training fold requires the matching offline practice archive.")
            result = finalize(folder, meta, stop=stop, progress=progress, exclude=fold)
        return result
    from titan_app.calibration.calibration_current import solve_currents

    archive = read_archive(folder, "L3", l3_plan)
    if not has_fit_data(archive):
        return None
    return solve(folder, archive, team, progress, stop, db, upstream=solve_currents)
