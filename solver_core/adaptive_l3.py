"""Image-only L3 acquisition with conditional priors and adaptive calibration."""

from pathlib import Path

from threadpoolctl import threadpool_limits

from .active_policy import select, feedback
from .calibration_fit import solve
from .image_condenser import solve_images
from .image_diffraction import diffraction_steps
from .image_radius import radius_steps
from .image_reduction import read_images
from .l3_compact import GUN_TARGETS, gun_steps, initial_steps
from .l1_protocol import write_json
from .l3_prior import predict_prior


def capture(camera):
    """Record a valid prefix, never starting a block that cannot be completed."""
    initial = initial_steps(camera.defaults, camera.m)
    required = len(initial) + (2 * len(GUN_TARGETS) if camera.m.get("compact") else 0)
    if camera.remaining < required:
        raise ValueError(f"L3 requires at least {required} more images. Only {camera.remaining} remain.")
    nominal = camera.m["nominal"]
    write_json(camera.path / "prior_initial.json", predict_prior(nominal))
    camera.capture(initial[:2], "Reference images")
    write_json(camera.path / "prior_reference.json", predict_prior(nominal, camera.path))
    camera.capture(initial[2:12], "Deflector references")
    drift = predict_prior(nominal, camera.path, stage="drift")
    write_json(camera.path / "prior_drift.json", drift)
    if camera.m.get("compact"):
        camera.m["gun_gain_prediction"] = drift["center"]["gun_deflector"]["gain_mT_per_unit"]
    camera.capture(initial[12:51], "C1, C2 and aperture")
    camera.capture(initial[51:], "Steering and matched hysteresis")
    if camera.m.get("compact"):
        camera.capture(gun_steps(camera.defaults, camera.m["gun_gain_prediction"]), "Gun drive sweep")
    anchors(camera)


def anchors(camera):
    for label, make in [("Au 200 diffraction", diffraction_steps), ("Pupil crossovers", radius_steps)]:
        steps = make(camera.defaults)
        if camera.remaining < len(steps):
            break
        camera.capture(steps, label)
    camera.finish()


def refine(camera, team, rounds, per_round, *, database=None, checkpoint=None, review=True):
    """Use only estimates from this measurement run. Training labels stay offline."""
    if database is None:
        from solver_api import open_database
        database = open_database

    folder = Path(camera.path)
    report = dict(rounds=[], checkpoints=[], limit=camera.cap, status="initial fit")
    policy = folder / "policy.json"
    history, past = {}, set()
    current = None
    with threadpool_limits(limits=1, user_api="blas"), database() as db:
        for i in range(rounds + 1):
            old = current
            archive = read_images(folder, camera.stop)
            current = solve(
                folder, archive, team, camera.progress, camera.stop, db, upstream=solve_images, warm=old
            )
            if checkpoint is not None:
                checkpoint(current)
            report["checkpoints"].append(
                dict(acquisitions=current["acquisitions"], unscaled_estimates=current["estimates"])
            )
            if old is not None:
                iteration = report["rounds"][-1]
                iteration["feedback"] = feedback(iteration["selected"], old, current, history)
                iteration["end"] = current["acquisitions"]
            report["insensitive"] = sorted(n for n in history if history[n] >= 2)
            if i == rounds:
                report["status"] = "rounds completed"
                break
            if camera.remaining < 2:
                report["status"] = "no complete probe fits in the remaining allowance"
                break
            write_json(policy, report)
            steps, entry = select(
                folder,
                camera.defaults,
                camera.remaining,
                per_round,
                past,
                history,
                stop=camera.stop,
                progress=camera.progress,
                refit_only=camera.m.get("refit_only", False),
            )
            if not steps:
                report["status"] = "no informative feasible probe"
                break
            entry["start"] = current["acquisitions"]
            report["rounds"].append(entry)
            report["status"] = "capturing"
            write_json(policy, report)
            camera.capture(steps, f"Adaptive round {i + 1}")
            camera.finish()
    write_json(policy, report)
    from .l3_finish import finish

    current = finish(folder, archive, stop=camera.stop, progress=camera.progress)
    if review:
        from .l1_review import build
        build(folder)
    return current


def collect(camera, team="Titan calibration", rounds=2, per_round=10):
    if rounds < 0 or per_round < 1 or not team.strip():
        raise ValueError("Expected a valid team, nonnegative rounds and positive probes per round.")
    capture(camera)
    return refine(camera, team, rounds, per_round)
