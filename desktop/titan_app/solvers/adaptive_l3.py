"""Image-only L3 acquisition with conditional priors and adaptive calibration."""

from pathlib import Path

from threadpoolctl import threadpool_limits

from titan_app.solvers.active_policy import attach_observations, feedback, prior_scales, select
from titan_app.calibration.calibration_fit import solve
from titan_app.free_preview import publish_fit as preview_fit
from titan_app.imaging.image_condenser import solve_images
from titan_app.imaging.image_diffraction import diffraction_steps
from titan_app.imaging.image_radius import radius_steps
from titan_app.imaging.image_reduction import anchor_observations, illumination_prefix, read_images
from titan_app.solvers.l3_compact import GUN_TARGETS, PREFIX, anchor_packets, gun_steps, initial_steps
from titan_app.solvers.l1_protocol import write_json
from titan_app.solvers.l3_prior import predict_prior
from titan_app.solvers.l3_solver import has_fit_data


def policy_report(camera):
    m = camera.m
    profile = "Adaptive" if m.get("adaptive") else "Compact" if m.get("compact") else "Full"
    return dict(profile=profile, seed=m["seed"], start=m["start"], limit=camera.cap,
                prior_sigma=prior_scales(m), rounds=[], checkpoints=[])


def _publish(camera, report, status):
    report.update(status=status, acquisitions=camera.m["acquisitions"])
    write_json(camera.path / "policy.json", report)


def publish_fit(camera, estimates, *, sigmas=None, stage):
    checkpoint = getattr(camera, "checkpoint", None)
    if checkpoint is not None and stage != "Illumination fit":
        checkpoint(estimates, sigmas=sigmas, stage=stage)
    preview_fit(camera, estimates, sigmas=sigmas, stage=stage)


def _record_prior(camera, name, prior):
    write_json(camera.path / f"prior_{name}.json", prior)
    if prior.get("sigma"):
        publish_fit(camera, prior["center"], sigmas=prior["sigma"], stage=f"{name.title()} prior")


def _capture_block(camera, steps, name, reserve=0):
    """Keep the rest of the required schedule affordable during retries."""
    camera.reserve = reserve
    try:
        camera.capture(steps, name)
    finally:
        camera.reserve = 0


def _early_steering(camera, initial, drift, report):
    from titan_app.solvers.early_policy import choose_anchors

    m = camera.m
    _publish(camera, report, "fitting illumination from the first 51 images")
    with threadpool_limits(limits=1, user_api="blas"):
        singles = illumination_prefix(camera.path, m, camera.stop)
        if not singles and m.get("steering_retries"):
            # Preserve every Compact anchor without inventing predictions for missing data.
            upstream = None
            early = dict(start=m["acquisitions"], anchor_order=list(range(len(anchor_packets(initial)))),
                         selected=[], decisions=[], stop_reason="Insufficient illumination for anchor ranking")
        else:
            upstream = solve_images(m["nominal"], singles, progress=camera.progress, stop=camera.stop)
            if drift.get("sigma"):
                # Keep all 52 axes even if the GUI never consumed the drift snapshot.
                publish_fit(camera, drift["center"] | upstream[0], sigmas=drift["sigma"] | upstream[1],
                            stage="Illumination + prior")
            else:
                publish_fit(camera, upstream[0], sigmas=upstream[1], stage="Illumination fit")
            _publish(camera, report, "ranking C2 anchor pairs")
            early = choose_anchors(initial, m, drift, upstream, report["prior_sigma"], camera.progress, camera.stop)
    early["plan_start"] = PREFIX
    report["early"] = early
    m["anchor_order"] = early["anchor_order"]
    ordered = initial_steps(camera.defaults, m)
    end = PREFIX + 2 * len(m["anchor_order"])
    _publish(camera, report, "capturing selected C2 anchor pairs")
    gun_count = 2 * len(GUN_TARGETS)
    _capture_block(camera, ordered[PREFIX:end], "Selected C2 anchors", len(ordered) - end + gun_count)
    early["end"] = m["acquisitions"]
    if early["selected"]:
        attach_observations(early, anchor_observations(camera.path, m, camera.stop), m)
    _publish(camera, report, "collecting isolated lenses and holdouts")
    _capture_block(camera, ordered[end:], "Steering and matched hysteresis", gun_count)
    return upstream


def capture(camera, report=None):
    """Record a valid prefix, never starting a block that cannot be completed."""
    initial = initial_steps(camera.defaults, camera.m)
    gun_count = 2 * len(GUN_TARGETS) if camera.m.get("compact") else 0
    required = len(initial) + gun_count
    if camera.remaining < required:
        raise ValueError(f"L3 requires at least {required} more images. Only {camera.remaining} remain.")
    nominal = camera.m["nominal"]
    unconditional = predict_prior(nominal)
    _record_prior(camera, "initial", unconditional)
    _capture_block(camera, initial[:2], "Reference images", required - 2)
    has_reference = not any(e["first"] == 2 and e["skipped"] for e in camera.m.get("steering_retries", []))
    # The rate model specifically expects the open reference in 002.npz.
    if ((camera.m.get("native_4k") or camera.m.get("sampling_policy"))
            and len(camera.m["frames"]) == 2 and has_reference):
        from dataclasses import asdict
        from titan_app.imaging.rate_forecast import save_forecast

        save_forecast(camera.path, camera.m["frames"][1], [asdict(s) for s in initial[12:PREFIX]])
    reference = predict_prior(nominal, camera.path) if has_reference else unconditional
    _record_prior(camera, "reference", reference)
    _capture_block(camera, initial[2:12], "Deflector references", required - 12)
    # The learned drift correction requires all five pairs at their original drives.
    # The optical fit can still use measurements at reduced drives.
    drift_changed = any(3 <= e["first"] <= 12 for e in camera.m.get("steering_retries", []))
    drift = predict_prior(nominal, camera.path, stage="drift") if has_reference and not drift_changed else reference
    _record_prior(camera, "drift", drift)
    if camera.m.get("compact"):
        camera.m["gun_gain_prediction"] = drift["center"]["gun_deflector"]["gain_mT_per_unit"]
    _capture_block(camera, initial[12:PREFIX], "C1, C2 and aperture", required - PREFIX)
    upstream = None
    if camera.m.get("adaptive"):
        if report is None:
            report = policy_report(camera)
        upstream = _early_steering(camera, initial, drift, report)
    else:
        _capture_block(camera, initial[PREFIX:], "Steering and matched hysteresis", gun_count)
    if camera.m.get("compact"):
        _capture_block(camera, gun_steps(camera.defaults, camera.m["gun_gain_prediction"]), "Gun drive sweep")
    anchors(camera)
    return upstream


def _probe_budget(camera):
    """Keep a feasible final C2 block when allocating extended projector rounds."""
    available = camera.remaining
    if not (camera.m.get("projector_scan") and camera.m.get("refine_c2")):
        return available
    # Each two-plane observation needs 12 frames. A projection needs four
    # more and cannot replace the first complete two-plane observation.
    reserve = max((n for n in (12, 16, 24, 28, 36, 40, 48, 52) if n <= available), default=0)
    return available - reserve


def anchors(camera):
    for label, make in [("Au 200 diffraction", diffraction_steps), ("Pupil crossovers", radius_steps)]:
        steps = make(camera.defaults)
        available = _probe_budget(camera)
        if available < len(steps):
            break
        guard = getattr(getattr(camera, "s", None), "run_guard", None)
        if guard is not None:
            from titan_app.solvers.l3_compact import acquisition_step
            if not guard.allows_block([acquisition_step(s, camera.m) for s in steps]):
                camera.m["skipped_for_budget"] = label
                break
        _capture_block(camera, steps, label, camera.remaining - available)
    camera.finish()


def _no_fit(camera, report):
    camera.m["no_fit"] = True
    camera.save()
    report["stop_reason"] = "Scan finished without usable illumination or steering data"
    _publish(camera, report, report["stop_reason"])


def refine(camera, team, rounds, per_round, *, report=None, upstream=None, database=None):
    """Use only estimates from this measurement run. Training labels stay offline."""
    from titan_app.solvers.solver_api import open_database
    from titan_app.solvers.l1_review import build

    folder = Path(camera.path)
    if report is None:
        report = policy_report(camera)
    if camera.m.get("no_fit") or (camera.m.get("steering_retries") and not camera.m["frames"]):
        return _no_fit(camera, report)
    _publish(camera, report, "initial fit")

    # The retained illumination observations never change in later rounds. A live
    # early fit can be reused. Independent archive replay fits the pixels anew.
    def fit_upstream(nominal, singles, progress, stop):
        if upstream is not None:
            return upstream
        return solve_images(nominal, singles, progress=progress, stop=stop)

    history, past = {}, set()
    current = None
    with threadpool_limits(limits=1, user_api="blas"), (open_database(database) if database is not None
                                                      else open_database()) as db:
        for i in range(rounds + 1):
            old = current
            archive = read_images(folder, camera.stop)
            if not has_fit_data(archive):
                return _no_fit(camera, report)
            entry = report["rounds"][-1] if i else report.get("early")
            if entry:
                attach_observations(entry, archive[1], archive[0])
                _publish(camera, report, "refitting measured images" if i else "initial fit")
            current = solve(
                folder, archive, team, camera.progress, camera.stop, db, upstream=fit_upstream, warm=old
            )
            publish_fit(camera, current["estimates"], stage=f"Round {i} fit" if i else "Joint fit")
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
            available = _probe_budget(camera)
            if available < 2:
                report["status"] = "no complete probe fits in the remaining allowance"
                if available < camera.remaining:
                    report["status"] = "remaining allowance reserved for C2 refinement"
                break
            _publish(camera, report, f"ranking probes for round {i + 1}")
            steps, entry = select(
                folder,
                camera.defaults,
                available,
                per_round,
                past,
                history,
                stop=camera.stop,
                progress=camera.progress,
                refit_only=camera.m.get("refit_only", False),
                projector_scan=camera.m.get("projector_scan", False),
            )
            if camera.m.get("projector_scan"):
                entry["c2_reserve"] = camera.remaining - available
                if not steps:
                    report["last_screen"] = entry
            if not steps:
                report["status"] = "no informative feasible probe"
                break
            entry["start"] = current["acquisitions"]
            if camera.m.get("steering_retries"):
                entry["plan_start"] = camera.m["requested"]
            report["rounds"].append(entry)
            _publish(camera, report, f"capturing round {i + 1}")
            _capture_block(camera, steps, f"Adaptive round {i + 1}", camera.remaining - available)
            camera.finish()
    report["stop_reason"] = report["status"]
    _publish(camera, report, "finalizing optical fit")
    from titan_app.solvers.l3_finish import finish

    current = finish(folder, archive, stop=camera.stop, progress=camera.progress)
    publish_fit(camera, current["estimates"], stage="Calibrated fit")
    if camera.m.get("refine_c2"):
        from titan_app.calibration.c2_refinement import extend

        _publish(camera, report, "refining C2 aperture height")
        current = extend(camera)
        publish_fit(camera, current["estimates"], stage="C2 refinement")
    build(folder)
    _publish(camera, report, report["stop_reason"])
    return current


def collect(camera, team="Titan calibration", rounds=0, per_round=10, *, database=None):
    if rounds < 0 or per_round < 1 or not team.strip():
        raise ValueError("Expected a valid team, nonnegative rounds and positive probes per round.")
    if camera.m.get("projector_scan"):
        if not rounds:
            raise ValueError("A projector scan needs at least one adaptive round.")
        camera.m["scan_settings"] = dict(rounds=rounds, per_round=per_round, cap=camera.cap)
    report = policy_report(camera)
    _publish(camera, report, "collecting references and illumination")
    try:
        upstream = capture(camera, report)
        return refine(camera, team, rounds, per_round, report=report, upstream=upstream, database=database)
    except InterruptedError:
        _publish(camera, report, "stopped by user")
        raise
    except Exception:
        _publish(camera, report, "run interrupted")
        raise
