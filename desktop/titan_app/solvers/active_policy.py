"""Choose L3 probes with a local response model fitted to simulated posterior draws."""

from collections import Counter
from dataclasses import replace
from functools import partial
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag

from titan_app.calibration.calibration_fit import check_stop
from titan_app.calibration.calibration_optics import Optics
from titan_app.calibration.calibration_plan import AP, C1, C2, C3, MINI, OL, DL, IL, P1, P2, UP, LOW, COILS, GUN, Plan
from titan_app.training.l3_allocation import weights


def _probe(defaults, name, fields, steering):
    """One indivisible probe uses both polarities and both lens directions."""
    p = Plan(defaults)
    description = name + "/" + "/".join(f"{k}={v:g}" for k, v in (fields | steering).items())
    for sign in (1, -1) if fields else (0,):
        p.add("adaptive", description, fields, {k: (v, 0.0) for k, v in steering.items()}, branch=sign)
    return [replace(s, commands=replace(s.commands, exposure_ms=1.0, binning=1)) for s in p.steps]


def _effective(nominal, estimates, n, drive):
    """Convert a normalized lens drive using scalar fits or [mean, sd] estimates."""
    gain = float(np.asarray(estimates[n]["gain"]).flat[0])
    ratio = float(np.asarray(estimates[n]["half_width_mm"]).flat[0]) / nominal[n]["half_width_mm"]
    if not (np.isfinite(gain) and np.isfinite(ratio) and gain > 0 and ratio > 0):
        raise ValueError(f"Invalid gain or width for {n}")
    return round(min(1.98, drive / (gain * np.sqrt(ratio))), 3)


def _projector_packets(defaults, nominal, estimates):
    # A strong second projector with the lower coil constrains P1's position.
    # A different entrance slope from DL makes the upper coil's z more visible.
    effective = partial(_effective, nominal, estimates)
    yield _probe(defaults, "P1_P2_lower", {P1: effective(P1, 0.49), P2: effective(P2, 1.60)}, {COILS[1]: 8.0})
    yield _probe(defaults, "DL_P2_upper", {DL: effective(DL, 0.48), P2: effective(P2, 0.80)}, {COILS[0]: 8.0})


def projector_steps(defaults, nominal, estimates):
    """Return the eight fixed study exposures in P1/P2 then DL/P2 order.

    Pass the pre-study submission's estimates or scalar fitted parameters.
    This constructs a schedule only. Camera.capture accounts for every frame.
    """
    return [step for packet in _projector_packets(defaults, nominal, estimates) for step in packet]


def _probes(defaults, nominal, estimates, *, projector_probes=False):
    probe = partial(_probe, defaults)

    for amp in (0.72, 1.0, 1.5, 2.0, 2.6, 3.0):
        yield probe(GUN, {}, {GUN: amp})
    for cond, amp in product((0.42, 0.95, 1.45, 1.85), (0.5, 1.3, 2.0)):
        yield probe(GUN, {C2: cond}, {GUN: amp})
    for c1, c2, c3 in ((0.08, 0.35, 0), (0.15, 0, 1.62), (0, 1.87, 1.79), (0.24, 0.42, 0)):
        yield probe(GUN, {k: v for k, v in [(C1, c1), (C2, c2), (C3, c3)] if v}, {GUN: 0.19})

    # The weak diffraction lens changes the entrance angle at the
    # second projector. Try either beam coil to disambiguate gain and z.
    effective = partial(_effective, nominal, estimates)
    for v, drive in product((0.27, 0.29, 0.31), (UP, LOW)):
        yield probe(P2, {DL: effective(DL, v), P2: effective(P2, 1.65)}, {drive: 5.0})
    yield probe(P2, {IL: effective(IL, 0.40), P2: effective(P2, 1.8)}, {COILS[1]: 3.0})
    for lens, settings in (
        (MINI, (1.0, 1.96)),
        (OL, (0.087, 0.122, 0.162)),
        (DL, (0.42, 0.59)),
        (IL, (0.45, 0.64)),
        (P1, (0.53, 0.73)),
        (P2, (0.77, 1.12, 1.52)),
    ):
        upper, lower = (UP, LOW) if lens in (MINI, OL) else COILS
        for field in settings:
            for steer in ({upper: 8.0}, {lower: 8.0}, {upper: 8.0, lower: -7.0}, {UP: 5.0, LOW: -5.0}):
                yield probe(lens, {lens: field}, steer)
    if projector_probes:
        yield from _projector_packets(defaults, nominal, estimates)


def _key(steps):
    s = steps[0]
    return json.dumps([s.group, s.commands.lenses, s.commands.deflectors], sort_keys=True)


def packet_label(packet):
    """Display the nonzero settings of the first steering command."""
    names = {C1: "C1", C2: "C2", C3: "C3", MINI: "Mini", OL: "OL", DL: "DL", IL: "IL", P1: "P1", P2: "P2",
             GUN: "GUN", UP: "BU", LOW: "BL", COILS[0]: "IU", COILS[1]: "IL defl."}
    cmd = packet[0].commands
    settings = [f"{names[n]} {v:g}" for n, v in cmd.lenses.items() if v]
    for n, (x, y) in cmd.deflectors.items():
        if x or y:
            settings.append(f"{names[n]} ({x:g}, {y:g})" if y else f"{names[n]} {x:g}")
    return " · ".join(settings)


def prior_scales(meta):
    """Physical one-sigma widths used to normalize the public L3 parameter list."""
    from titan_app.environment import configure

    configure()
    from mlm3.column_oracle.score import prior_sigma

    return {f"{n}.{k}": float(prior_sigma(k, meta["nominal"][n])) for n, keys in meta["hidden"].items() for k in keys}


def physical_sigmas(axes, cov, scales):
    """Convert the planner's prior-normalized covariance to physical units."""
    return {
        key: float(sd * scales[key])
        for key, sd in zip((".".join(axis) for axis in axes), np.sqrt(np.maximum(cov.diagonal(), 0.0)), strict=True)
    }


def _posterior(nominal, sub, diag, prior):
    """Transport conditioned ML proposals to the current two-stage uncertainty."""
    from mlm3.column_oracle.score import prior_sigma

    u = diag["upstream"]
    axes = [tuple(s.split(".")) for s in diag["optical_columns"] + u["columns"]]
    cov = block_diag(diag["optical_covariance_prior_units"], u["covariance_prior_units"])
    scale = np.array([prior_sigma(k, nominal[n]) for n, k in axes])
    center = np.array([sub["estimates"][n][k][0] for n, k in axes])
    proposals = np.array([[s[n][k] for n, k in axes] for s in prior["candidates"]])
    z = (proposals - proposals.mean(axis=0)) / scale
    # Whiten to avoid counting the observed drift twice, then impose the
    # inferred gain/position correlations. Use common draws for every probe.
    basis = np.linalg.svd(z, full_matrices=False)[0] * np.sqrt(len(z) - 1)
    trial = center + (basis @ np.linalg.cholesky(cov).T) * scale
    for i, (n, k) in enumerate(axes):
        bounds = (0.0005, 0.005) if k == "hysteresis" else nominal[n][k] + np.array([-2.5, 2.5]) * scale[i]
        trial[:, i] = np.clip(trial[:, i], *bounds)
    params = []
    for t in trial:
        p = {}
        for (n, k), v in zip(axes, t, strict=True):
            p.setdefault(n, {})[k] = float(v)
        params.append(p)
    return axes, cov, (trial - center) / scale, params


def _rejection(y, binning):
    if not np.isfinite(y).all():
        return "Invalid model response"
    if np.max(np.abs(y[:, :2]) + y[:, 2:]) > 25500:
        return "Outside field of view"
    if np.min(y[:, 2]) < 1.8 * 14 * binning:
        return "Pupil too small"


def _noise(y):
    r = np.mean(y[:, 2])
    pos = 0.07 + 0.00047 * r + 0.000035 * np.linalg.norm(y.mean(0)[:2])
    return np.array([pos, pos, 0.12 + 0.00075 * r])


def _branch_response(model, step, axes, x, params, *, trace=None):
    cmd = step.commands
    active = {n for n, v in cmd.lenses.items() if v} | {n for n, v in cmd.deflectors.items() if any(v)}
    ids = [i for i, (n, k) in enumerate(axes) if n in active or n == "c2_aperture"]
    # Both polarities are acquired. Forecast only positive steering on each branch.
    y = np.array([model.predict(cmd, p, step.branch) for p in params])
    reason = _rejection(y, cmd.binning)
    if reason:
        if trace is not None:
            trace["reason"] = reason
        return None
    if trace is not None:
        trace["predicted"] = y.mean(0).tolist()
    noise = _noise(y)
    q = x[:, ids]
    q = q - q.mean(0)
    std = np.maximum(q.std(0), 1.0e-8)
    q /= std
    b = np.linalg.solve(q.T @ q + 0.005 * np.eye(len(ids)), q.T @ (y - y.mean(0)))
    err = (y - q @ b).std(axis=0)
    H = np.zeros((len(noise), len(axes)))
    H[:, ids] = (b / std[:, None]).T
    return H / np.hypot(noise, err)[:, None]


def _regress(model, packet, axes, x, params, *, both_branches=False, trace=None):
    """Score one sign per branch and reject a packet if either image is unusable."""
    first = _branch_response(model, packet[0], axes, x, params, trace=trace)
    if first is None or not both_branches or len(packet) == 2:
        return first
    falling = {}
    second = _branch_response(model, packet[2], axes, x, params, trace=falling)
    if second is None:
        if trace is not None:
            trace["reason"] = falling["reason"]
        return None
    # Both branches share model error. Average their information matrices so
    # identical responses give the original single-branch planning score.
    return np.vstack((first, second)) / np.sqrt(2.0)


def _gain(cov, h):
    cross = cov @ h.T
    change = cross @ np.linalg.solve(np.eye(len(h)) + h @ cross, cross.T)
    before = np.sqrt(np.maximum(cov.diagonal(), 0.0))
    after = np.sqrt(np.maximum((cov - change).diagonal(), 0.0))
    return before - after, change


def feedback(chosen, previous, current, history):
    """Stop spending packets after two consecutive rounds of negligible progress."""
    events = {}
    for n in {a["component"] for a in chosen}:
        z, sd = previous["estimates"][n]["z_mm"]
        value, width = current["estimates"][n]["z_mm"]
        fixed = n in (C1, C2, AP)
        flat = not fixed and abs(value - z) < 0.20 * sd and width >= 0.95 * sd
        history[n] = (history.get(n, 0) + 1) if flat else 0
        events[n] = dict(
            delta_mm=value - z,
            before_sd_mm=sd,
            after_sd_mm=width,
            held_fixed=fixed,
            flat_rounds=history[n],
            insensitive=history[n] >= 2,
        )
    return events


def targets(axes, refit_only):
    """Fixed upstream variables always remain in the optical covariance."""
    return {n for n, _ in axes if not refit_only or n not in (C1, C2, AP)}


def attach_observations(entry, rows, meta):
    """Match each forecast to its first positive-polarity image, before pairing.

    `rows` are the per-frame measurements from read_images. The camera count
    includes shots before this run, but the image index is local to the archive.
    Rejected or mismatched frames must never become zero-valued observations.
    """
    # Plan positions include skipped groups. Files contain only retained frames,
    # and camera counters also charge discarded attempts.
    by_index = {row["index"]: row for row in rows}
    positions = {frame.get("plan_index", i): i for i, frame in enumerate(meta["frames"], 1)}
    before = entry.get("plan_start", entry["start"] - meta["start"])
    for choice, decision in zip(entry["selected"], entry["decisions"], strict=True):
        candidate = next(c for c in decision["candidates"] if c["id"] == decision["chosen"])
        first = before + 1
        index = positions.get(first)
        before += choice["frames"]
        candidate["measured"] = None
        candidate.pop("measurement_note", None)
        row = by_index.get(index)
        if row is None:
            candidate["measurement_note"] = "Missing frame"
            continue
        frame = meta["frames"][index - 1]
        discarded = sum(e["after"] - e["before"] for e in meta.get("steering_retries", []) if e["first"] <= first)
        cmd = frame["commands"]
        key = json.dumps([frame["group"], cmd["lenses"], cmd["deflectors"]], sort_keys=True)
        if (
            key != choice["command_key"]
            or frame["count"] != meta["start"] + index + discarded
            or frame["sign"] != 1
            or frame["branch"] != int(any(cmd["lenses"].values()))
            or frame["mode"] != choice["mode"]
            or any(frame[k] != row[k] for k in ("group", "mode", "sign", "branch"))
        ):
            candidate["measurement_note"] = "Frame does not match selected command"
            continue
        values = [row.get(k) for k in ("x_um", "y_um", "radius_um")]
        if row.get("rejected") or None in values or not np.isfinite(values).all() or values[2] <= 0:
            candidate["measurement_note"] = row.get("rejected") or "Invalid pupil measurement"
            continue
        candidate["measured"] = [float(v) for v in values]


def select(
    folder, defaults, remaining, count, past, history, stop=None, progress=None, refit_only=False,
    *, projector_probes=False, projector_scan=False,
):
    """Optionally rank fixed or densely screened projector probes alongside existing probes.

    With either option all lens packets use both hysteresis directions for prediction.
    The selected packets still consume their full frame counts.
    """
    def read(name):
        return json.loads((Path(folder) / (name + ".json")).read_bytes())

    check_stop(stop)
    meta, sub, diag, prior = [read(s) for s in ("experiment", "submission", "diagnostics", "prior_drift")]
    model = Optics(meta["nominal"])
    scales = prior_scales(meta)
    axes, cov, x, params = _posterior(meta["nominal"], sub, diag, prior)
    weight = weights(meta["seed"])
    factors = np.array([(4.0 if k == "z_mm" else 1.0) * weight.get(n, 1.0) for n, k in axes])
    options, traces = {}, {}
    probes = list(_probes(defaults, meta["nominal"], sub["estimates"], projector_probes=projector_probes))
    scan_targets, scan_left, extra = {}, {}, {}
    blocked = set(past)
    if projector_scan:
        from titan_app.solvers.projector_scan import confirm, shortlist

        # Match the actual steering controls across groups, even after a replay.
        for frame in meta.get("frames", []):
            if frame["group"] != "holdout" and frame["sign"] == 1:
                cmd = frame["commands"]
                if not cmd["specimen"] and not cmd["ht_volts"]:
                    blocked.add(json.dumps(["adaptive", cmd["lenses"], cmd["deflectors"]], sort_keys=True))
        additions, screen = shortlist(
            model, defaults, sub["estimates"], blocked | {_key(p) for p in probes}, remaining, stop, progress
        )
        extra["projector_scan"] = screen
        for target, packet in additions:
            scan_targets[_key(packet)] = target
            scan_left[target] = screen["packet_limit_per_target"]
            probes.append(packet)
    for i, packet in enumerate(probes):
        check_stop(stop)
        if progress and i % 5 == 0:
            progress(i, len(probes), "L3 / learning local scan responses")
        token = _key(packet)
        if token in traces:
            continue
        trace = traces[token] = dict(
            id=f"p{i + 1}", label=packet_label(packet), component=scan_targets.get(token, packet[0].mode.split("/")[0]),
            frames=len(packet), score=None, reason="", predicted=None, measured=None,
        )
        if token in blocked:
            trace["reason"] = "Already acquired"
            continue
        if len(packet) > remaining:
            trace["reason"] = "Insufficient budget"
            continue
        try:
            h = _regress(model, packet, axes, x, params, both_branches=projector_probes or projector_scan, trace=trace)
        except (ValueError, np.linalg.LinAlgError):
            trace["reason"] = "Invalid model response"
            continue
        if h is not None:
            options[token] = packet, h
    selected, steps, decisions, usage = [], [], [], Counter()
    eligible = targets(axes, refit_only)
    limits = {n: max(1, int(np.ceil(count * weight.get(n, 1.0) / 4))) for n in sorted(eligible)}
    while len(selected) < count:
        check_stop(stop)
        best = None
        candidates = {token: dict(trace) for token, trace in traces.items()}
        for token, (packet, h) in options.items():
            candidate = candidates[token]
            if len(packet) > remaining:
                candidate["reason"] = "Insufficient budget"
                continue
            if token in scan_targets and not scan_left[scan_targets[token]]:
                candidate["reason"] = "Projector scan quota reached"
                continue
            reduction, change = _gain(cov, h)
            by_name = Counter()
            for (n, k), v in zip(axes, factors * reduction):
                if n in eligible:
                    by_name[n] += v
            name = max(by_name, key=by_name.get)
            candidate["component"] = name
            if usage[name] >= limits[name] or history.get(name, 0) >= 2:
                candidate["reason"] = "Two flat rounds" if history.get(name, 0) >= 2 else "Round quota reached"
                continue
            score = sum(by_name.values()) / len(packet)
            if not np.isfinite(score) or score <= 0.00005:
                candidate["reason"] = "Below gain threshold"
                continue
            candidate.update(score=float(score), reason="Lower gain per image")
            if best is None or score > best[0]:
                best = score, token, name, change
        if best is None:
            break
        score, token, name, decrease = best
        packet, _ = options.pop(token)
        if token in scan_targets and not confirm(meta, sub["estimates"], steps, packet, screen, stop, progress):
            traces[token]["reason"] = "Free Control rejected the packet"
            continue
        chosen = candidates[token]
        chosen["reason"] = "Selected"
        traces[token].update(reason="Already selected", component=name)
        before = physical_sigmas(axes, cov, scales)
        cov = cov - decrease
        decisions.append(dict(
            chosen=chosen["id"],
            candidates=sorted(candidates.values(), key=lambda c: c["score"] or 0, reverse=True),
            sigma_before=before, sigma_after=physical_sigmas(axes, cov, scales),
        ))
        remaining -= len(packet)
        usage[name] += 1
        if token in scan_targets:
            scan_left[scan_targets[token]] -= 1
        past.add(token)
        selected.append(
            dict(
                id=chosen["id"],
                component=name,
                mode=packet[0].mode,
                group=packet[0].group,
                command_key=token,
                expected_gain_per_image=float(score),
                frames=len(packet),
            )
        )
        steps.extend(packet)
    return steps, dict(
        prior_rows=prior["training_rows"],
        simulated_responses=model.calls,
        allocation=weight,
        packet_limits=limits,
        refit_only=refit_only,
        selected=selected,
        decisions=decisions,
        **extra,
    )
