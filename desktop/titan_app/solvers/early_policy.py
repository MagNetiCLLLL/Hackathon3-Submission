"""Decide which matched C2 anchors to measure after the 51-image prefix."""

import numpy as np

from titan_app.solvers.active_policy import _gain, _key, _posterior, _regress, packet_label, physical_sigmas
from titan_app.calibration.calibration_fit import check_stop
from titan_app.calibration.calibration_optics import Optics
from titan_app.calibration.calibration_plan import AP, C1, C2
from titan_app.solvers.l3_compact import acquisition_step, anchor_packets
from titan_app.solvers.l3_prior import AXES


# Experimental stopping rule. Keep at least one matched setting per lens.
# A second setting must add at least this fraction of that lens's first gain.
MIN_RELATIVE_GAIN = 0.50


def _distribution(meta, drift, upstream, scales):
    """Measured nine-axis condenser block plus the drift-conditioned optical prior."""
    base, sd, info = upstream
    center, widths = drift["center"] | base, drift["sigma"] | sd
    estimates = {n: {k: [v, widths[n][k]] for k, v in fields.items()} for n, fields in center.items()}
    optical = [(n, k) for n, k in AXES if n not in base]
    var = [(widths[n][k] / scales[f"{n}.{k}"]) ** 2 for n, k in optical]
    diag = dict(upstream=info, optical_columns=[".".join(a) for a in optical],
                optical_covariance_prior_units=np.diag(var))
    return _posterior(meta["nominal"], {"estimates": estimates}, diag, drift)


def _rank(packets, responses, details, axes, cov, scales):
    """Greedy projected covariance updates. Measurements are refit together later."""
    factors = np.array([0.0 if n in (C1, C2, AP) else 4.0 if k == "z_mm" else 1.0 for n, k in axes])
    remaining = list(range(len(packets)))
    first, order, selected, decisions = {}, [], [], []
    while remaining:
        candidates, changes, feasible = [], {}, []
        for j in remaining:
            lens = packets[j][0].mode
            item = details[j].copy()
            candidates.append(item)
            h = responses[j]
            if h is None:
                # Avoid deleting a required setting purely because the public
                # response model cannot predict it. Do not assign a fictitious gain.
                item["reason"] += " · retain Compact setting"
                feasible.append((-1.0, j, item))
                continue
            reduction, changes[j] = _gain(cov, h)
            score = item["score"] = float(factors @ reduction / len(packets[j]))
            if lens in first and score <= max(5e-5, MIN_RELATIVE_GAIN * first[lens]):
                item["reason"] = "Low marginal gain"
                continue
            item["reason"] = "Lower gain per image"
            feasible.append((score, j, item))
        if not feasible:
            break
        _, j, winner = max(feasible, key=lambda a: a[0])
        packet, lens = packets[j], packets[j][0].mode
        before = physical_sigmas(axes, cov, scales)
        if j in changes:
            winner["reason"] = "Selected · extra pair" if lens in first else "Selected · first pair"
            first.setdefault(lens, winner["score"])
            cov = cov - changes[j]
        decisions.append(dict(chosen=winner["id"], candidates=sorted(
            candidates, key=lambda c: c["score"] or 0.0, reverse=True),
                              sigma_before=before, sigma_after=physical_sigmas(axes, cov, scales)))
        order.append(j)
        remaining.remove(j)
        selected.append(dict(id=winner["id"], component=lens, group="anchor", mode=lens,
                             command_key=_key(packet), expected_gain_per_image=winner["score"], frames=len(packet)))
    return dict(anchor_order=order, selected=selected, decisions=decisions,
                skipped=candidates if remaining else [], saved_images=2 * len(remaining),
                stop_reason="Low marginal gain" if remaining else "All anchor settings retained")


def choose_anchors(initial, meta, drift, upstream, scales, progress=None, stop=None):
    """Simulate each option on common draws without calling the challenge camera."""
    check_stop(stop)
    axes, cov, x, params = _distribution(meta, drift, upstream, scales)
    model = Optics(meta["nominal"])
    packets = anchor_packets([acquisition_step(s, meta) for s in initial])
    responses, details = [], []
    for j, packet in enumerate(packets):
        check_stop(stop)
        if progress:
            progress(j, len(packets), "L3 / comparing matched C2 anchors")
        record = dict(id=f"anchor-{j}", component=packet[0].mode, label=packet_label(packet),
                      frames=len(packet), score=None, predicted=None, measured=None, reason="")
        try:
            response = _regress(model, packet, axes, x, params, trace=record)
        except (ValueError, np.linalg.LinAlgError):
            response, record["reason"] = None, "Unstable response"
        details.append(record)
        responses.append(response)
    check_stop(stop)
    entry = _rank(packets, responses, details, axes, cov, scales)
    entry.update(start=meta["acquisitions"], simulated_responses=model.calls, min_relative_gain=MIN_RELATIVE_GAIN)
    return entry


def example():
    """Build a forecast-only replay from public optics with a hypothetical upstream fit."""
    from titan_app.solvers.active_policy import prior_scales
    from titan_app.calibration.calibration_current import _AXES
    from titan_app.free_model import FreeModel
    from titan_app.solvers.l3_compact import initial_steps
    from titan_app.solvers.l3_prior import predict_prior

    model = FreeModel()
    try:
        meta = model.prepare("L3")
    finally:
        model.close()
    meta.update(adaptive=True, compact=True, native_4k=True, reduced_drive=True, acquisitions=0)
    scales = prior_scales(meta)
    prior = predict_prior(meta["nominal"])
    center = {n: prior["center"][n] for n in (C1, C2, AP)}
    sd = {n: {k: 0.1 * scales[f"{n}.{k}"] for k in center[n]} for n in center}
    info = dict(columns=[".".join(a) for a in _AXES], covariance_prior_units=np.eye(len(_AXES)) * .01)
    entry = choose_anchors(initial_steps(meta["defaults"], meta), meta, prior, (center, sd, info), scales)
    return dict(profile="Offline example", status="Forecast only · hypothetical illumination fit",
                acquisitions=0, prior_sigma=scales, early=entry, checkpoints=[], rounds=[])


if __name__ == "__main__":
    from titan_app.environment import HERE
    from threadpoolctl import threadpool_limits
    from titan_app.solvers.l1_protocol import write_json

    with threadpool_limits(limits=1, user_api="blas"):
        path = HERE / "examples" / "l3_anchors" / "policy.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, example())
        print(path)
