"""Local optics screen for adaptive L3 probes. Never opens a camera."""

from collections import Counter
from dataclasses import asdict

import numpy as np

from titan_app.calibration.calibration_fit import check_stop
from titan_app.calibration.calibration_plan import COILS, DL, P1, P2
from titan_app.solvers.active_policy import _key, _noise, _probe, _rejection


# Target axial coordinate, swept lens, other apparent drives, steering coil.
SWEEPS = (
    (P1, P1, {}, COILS[1]),
    (P2, P2, {}, COILS[0]),
    (P1, P1, {P2: 1.60}, COILS[1]),
    (P2, P2, {P1: 0.49}, COILS[0]),
    (COILS[0], DL, {P2: 0.80}, COILS[0]),
)
Z_STEP_MM = 0.01
GRID = 201


def confirm(meta, estimates, steps, packet, report, stop=None, progress=None):
    """Veto a nominated scan packet before committing its cost or covariance update."""
    from titan_app.imaging.pupil_image import measure_pupil
    from titan_app.solvers.forward_render import ForwardRenderer

    checks = report.setdefault("free_control_checks", [])
    result = dict(mode=packet[0].mode, pupils=[], reason="")
    checks.append(result)
    # Include earlier selected packets when reconstructing lens directions.
    frames = meta["frames"] + [asdict(s) for s in (*steps, *packet)]
    model = ForwardRenderer(dict(meta, frames=frames))
    try:
        for j, step in enumerate(packet):
            check_stop(stop)
            if progress:
                progress(j, len(packet), "L3 / checking projector setting in Free Control")
            index = len(frames) - len(packet) + j + 1
            seed = 21000000 + j
            frame = model.render(index, estimates, seed)
            report["free_control_renders"] += 1
            if frame.commands != step.commands:
                raise RuntimeError("Free Control did not reproduce projector controls.")
            image = frame.shot["image"]
            try:
                value, _ = measure_pupil(image, (0, 0), image.shape, step.commands.binning)
            except ValueError as exc:
                result["reason"] = str(exc)
                return False
            result["pupils"].append(dict(sign=step.sign, branch=step.branch, noise_seed=seed,
                                         xy_radius_um=value.tolist(), counts=int(image.sum())))
            result["reason"] = _rejection(value[None], step.commands.binning) or ""
            if result["reason"]:
                return False
    finally:
        model.close()
    return True


def _sweep(model, defaults, center, excluded, target, lens, fixed, coil, stop, progress):
    """Nominate separated settings by Z response, excitation slope and proximity to a pupil minimum."""
    z = center[target]["z_mm"]
    shifted = [center | {target: center[target] | {"z_mm": z + sign * Z_STEP_MM}} for sign in (1, -1)]
    curve = np.full((GRID, 2, 3), np.nan)
    rejected = Counter()
    pool = {}
    for i in range(GRID):
        check_stop(stop)
        if progress and i % 25 == 0:
            progress(i, GRID, f"L3 / scanning {lens} for {target} Z")
        packet = _probe(defaults, f"scan/{target}", fixed | {lens: i / 100}, {coil: 8.0})
        cmd = packet[0].commands
        try:
            # Only one approach is reachable at each endpoint. These points
            # supply neighbouring slopes, never a matched acquisition.
            if i > 0:
                curve[i, 0] = model.predict(cmd, center, 1)
            if i < GRID - 1:
                curve[i, 1] = model.predict(cmd, center, -1)
            if i in (0, GRID - 1):
                continue
            reason = _rejection(curve[i], cmd.binning)
            if reason or _key(packet) in excluded:
                rejected[reason or "Existing command"] += 1
                continue
            # Use a symmetric Z perturbation on the rising branch only to
            # screen. Final gain uses the full posterior on both branches.
            y = np.array([model.predict(cmd, p, 1) for p in shifted])
            reason = _rejection(y, cmd.binning)
            if reason:
                rejected[reason] += 1
                continue
            sensitivity = float(np.linalg.norm((y[0] - y[1]) / (2 * _noise(curve[i]))))
            if sensitivity > 0:
                pool[i] = (packet, sensitivity)
            else:
                rejected["No Z response"] += 1
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            rejected["Invalid model response"] += 1

    # Keep branches separate, including at the edges. A tiny or clipped
    # minimum can nominate a usable flank but cannot be selected itself.
    r = curve[:, :, 2]
    turns = np.flatnonzero(np.any((r[1:-1] < r[:-2]) & (r[1:-1] <= r[2:]), axis=1)) + 1
    slopes = {}
    for i in pool:
        delta = curve[[i + 1, i - 1], [0, 1]] - curve[i]
        slopes[i] = float(np.linalg.norm(delta / _noise(curve[i]))) if np.isfinite(delta).all() else 0.
    trace = dict(target=target, lens=lens, fixed=fixed, coil=coil, drive=8.0,
                 minima=(turns / 100).tolist(), eligible=len(pool), rejected=dict(rejected), shortlist=[])
    packets = []
    choices = [("Z response", lambda i: pool[i][1]), ("Excitation slope", slopes.get)]
    if turns.size:
        choices.append(("Pupil minimum", lambda i: (-min(abs(turns - i)), pool[i][1])))
    for reason, score in choices:
        if not pool:
            break
        i = max(pool, key=score)
        packet, response = pool[i]
        packets.append(packet)
        excluded.add(_key(packet))
        trace["shortlist"].append(dict(mode=packet[0].mode, excitation=i / 100, reason=reason,
                                       z_response_sigma=response, step_response_sigma=slopes[i]))
        # Separate nominees in the same sweep by at least five grid steps.
        pool = {j: value for j, value in pool.items() if abs(i - j) >= 5}
    return packets, trace


def shortlist(model, defaults, estimates, excluded, remaining, stop=None, progress=None):
    """Screen at most 15 matched proposals for the joint covariance ranking."""
    check_stop(stop)
    report = dict(start=0., end=2., step=0.01, positions=GRID, z_step_mm=Z_STEP_MM,
                  packet_limit_per_target=2, simulated_responses=0, free_control_renders=0, sweeps=[])
    if remaining < 4:
        report["skipped"] = "Insufficient budget"
        return [], report
    center = {n: {k: float(np.asarray(v).flat[0]) for k, v in fields.items()} for n, fields in estimates.items()}
    before = model.calls
    additions = []
    excluded = set(excluded)
    for target, lens, fixed, coil in SWEEPS:
        packets, trace = _sweep(model, defaults, center, excluded, target, lens, fixed, coil, stop, progress)
        additions.extend((target, packet) for packet in packets)
        report["sweeps"].append(trace)
    report["simulated_responses"] = model.calls - before
    return additions, report
