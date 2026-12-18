"""Choose L3 probes with a local response model fitted to simulated posterior draws."""

from collections import Counter
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag

from .calibration_fit import check_stop
from .calibration_optics import Optics
from .calibration_plan import AP, C1, C2, C3, MINI, OL, DL, IL, P1, P2, UP, LOW, COILS, GUN, Plan
from .l3_allocation import weights
from .l3_practice import HYSTERESIS_MAX


def _probes(defaults, nominal, estimates):
    """One indivisible probe uses both polarities and both lens directions."""

    def probe(name, fields, steering):
        p = Plan(defaults)
        description = name + "/" + "/".join(f"{k}={v:g}" for k, v in (fields | steering).items())
        for sign in (1, -1) if fields else (0,):
            p.add("adaptive", description, fields, {k: (v, 0.0) for k, v in steering.items()}, branch=sign)
        return [replace(s, commands=replace(s.commands, exposure_ms=1.0, binning=1)) for s in p.steps]

    for amp in (0.72, 1.0, 1.5, 2.0, 2.6, 3.0):
        yield probe(GUN, {}, {GUN: amp})
    for cond, amp in product((0.42, 0.95, 1.45, 1.85), (0.5, 1.3, 2.0)):
        yield probe(GUN, {C2: cond}, {GUN: amp})
    for c1, c2, c3 in ((0.08, 0.35, 0), (0.15, 0, 1.62), (0, 1.87, 1.79), (0.24, 0.42, 0)):
        yield probe(GUN, {k: v for k, v in [(C1, c1), (C2, c2), (C3, c3)] if v}, {GUN: 0.19})

    # The weak diffraction lens changes the entrance angle at the
    # second projector. Try either beam coil to disambiguate gain and z.
    def effective(n, drive):
        gain = estimates[n]["gain"][0]
        ratio = estimates[n]["half_width_mm"][0] / nominal[n]["half_width_mm"]
        return round(min(1.98, drive / (gain * np.sqrt(ratio))), 3)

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


def _key(steps):
    s = steps[0]
    return json.dumps([s.group, s.commands.lenses, s.commands.deflectors], sort_keys=True)


def axial_probe(defaults):
    """Free Control P2 design, rank 1. Keep its original dose and pixel pitch."""
    p = Plan(defaults)
    for branch in (1, -1):
        p.add("adaptive", "p2_axial_1", {P1: .35, P2: 1.40}, {COILS[1]: (5., 0.)}, branch=branch)
    return [replace(s, commands=replace(s.commands, binning=1)) for s in p.steps]


def _swap_axial(mode, defaults, model, axes, x, params, cov, design, selected, steps,
                past, factors, eligible, stop):
    """Compare the final quartet against rank 1, conditioned on every shared packet."""
    packet = axial_probe(defaults)
    token = _key(packet)
    if token in past:
        return dict(mode=mode, status="already selected")
    index = next((i for i in reversed(range(len(selected))) if selected[i]["frames"] == 4), None)
    if index is None:
        return dict(mode=mode, status="no quartet to replace")
    try:
        # The standard scan forecasts one branch. Verify the opposite one also fits
        # the detector, but do not double count the new packet's expected gain.
        h = _regress(model, packet, axes, x, params)
        check_stop(stop)
        if h is None or _regress(model, packet[2:], axes, x, params) is None:
            return dict(mode=mode, status="unsafe pupil")
    except (ValueError, np.linalg.LinAlgError):
        return dict(mode=mode, status="unresolved response")
    for i, other in enumerate(design):
        if i != index:
            cov = cov - _gain(cov, other)[1]
    z = axes.index((P2, "z_mm"))
    baseline = _gain(cov, design[index])[0][z]
    reduction = _gain(cov, h)[0]
    info = dict(mode=mode, index=index, original_z_gain=float(baseline),
                axial_z_gain=float(reduction[z]), units="prior sigma")
    if mode == "auto" and reduction[z] <= baseline:
        return dict(info, status="kept original")
    offset = sum(r["frames"] for r in selected[:index])
    old = selected.pop(index)
    past.remove(old["command_key"])
    past.add(token)
    del steps[offset:offset+4]
    steps.extend(packet)
    score = sum(v for (n, _), v in zip(axes, factors * reduction) if n in eligible) / 4
    selected.append(dict(component=P2, mode=packet[0].mode, group=packet[0].group, command_key=token,
                         expected_gain_per_image=float(score), frames=4))
    return dict(info, status="replaced", replaced=old)


def _posterior(nominal, sub, diag, prior):
    """Transport conditioned ML proposals to the current two-stage uncertainty."""
    from .public_design import prior_sigma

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
        bounds = (0.0, HYSTERESIS_MAX) if k == "hysteresis" else nominal[n][k] + np.array([-2.5, 2.5]) * scale[i]
        trial[:, i] = np.clip(trial[:, i], *bounds)
    params = []
    for t in trial:
        p = {}
        for (n, k), v in zip(axes, t, strict=True):
            p.setdefault(n, {})[k] = float(v)
        params.append(p)
    return axes, cov, (trial - center) / scale, params


def _regress(model, packet, axes, x, params):
    first = packet[0]
    cmd = first.commands
    active = {n for n, v in cmd.lenses.items() if v} | {n for n, v in cmd.deflectors.items() if any(v)}
    ids = [i for i, (n, k) in enumerate(axes) if n in active or n == "c2_aperture"]
    # Use one polarity in planning. Both are acquired to cancel offsets.
    y = np.array([model.predict(cmd, p, first.branch) for p in params])
    if (
        not np.isfinite(y).all()
        or np.max(np.abs(y[:, :2]) + y[:, 2:]) > 25500
        or np.min(y[:, 2]) < 1.8 * 14 * cmd.binning
    ):
        return None
    r = np.mean(y[:, 2])
    pos = 0.07 + 0.00047 * r + 0.000035 * np.linalg.norm(y.mean(0)[:2])
    noise = np.array([pos, pos, 0.12 + 0.00075 * r])
    q = x[:, ids]
    q = q - q.mean(0)
    std = np.maximum(q.std(0), 1.0e-8)
    q /= std
    b = np.linalg.solve(q.T @ q + 0.005 * np.eye(len(ids)), q.T @ (y - y.mean(0)))
    err = (y - q @ b).std(axis=0)
    H = np.zeros((len(noise), len(axes)))
    H[:, ids] = (b / std[:, None]).T
    return H / np.hypot(noise, err)[:, None]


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


def select(folder, defaults, remaining, count, past, history, stop=None, progress=None, refit_only=False,
           *, allowed=None):
    def read(name):
        return json.loads((Path(folder) / (name + ".json")).read_bytes())

    meta, sub, diag, prior = [read(s) for s in ("experiment", "submission", "diagnostics", "prior_drift")]
    axial = meta.get("p2_axial", "off") if meta.get("compact") else "off"
    if axial not in ("off", "auto", "on"):
        raise ValueError("p2_axial must be off, auto or on.")
    model = Optics(meta["nominal"])
    axes, cov, x, params = _posterior(meta["nominal"], sub, diag, prior)
    initial_cov, design = cov, []
    weight = weights(meta["seed"])
    factors = np.array([(4.0 if k == "z_mm" else 1.0) * weight.get(n, 1.0) for n, k in axes])
    options = {}
    probes = list(_probes(defaults, meta["nominal"], sub["estimates"]))
    if allowed is not None:
        probes = [p for p in probes if any(p[0].commands.lenses.get(n, 0.) or
                                         any(p[0].commands.deflectors.get(n, ())) for n in allowed)]
    for i, packet in enumerate(probes):
        check_stop(stop)
        if progress and i % 5 == 0:
            progress(i, len(probes), "L3 / learning local scan responses")
        token = _key(packet)
        if token in past or token in options or len(packet) > remaining:
            continue
        try:
            h = _regress(model, packet, axes, x, params)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if h is not None:
            options[token] = packet, h
    selected, steps, usage = [], [], Counter()
    eligible = targets(axes, refit_only)
    if allowed is not None:
        eligible.intersection_update(allowed)
        if not eligible:
            raise ValueError("No eligible components in the adaptive scan.")
    limits = {n: max(1, int(np.ceil(count * weight.get(n, 1.0) / 4))) for n in sorted(eligible)}
    for _ in range(count):
        best = None
        for token, (packet, h) in options.items():
            if len(packet) > remaining:
                continue
            reduction, change = _gain(cov, h)
            by_name = Counter()
            for (n, k), v in zip(axes, factors * reduction):
                if n in eligible:
                    by_name[n] += v
            name = max(by_name, key=by_name.get)
            if usage[name] >= limits[name] or history.get(name, 0) >= 2:
                continue
            score = sum(by_name.values()) / len(packet)
            if score > 0.00005 and (best is None or score > best[0]):
                best = score, token, name, change
        if best is None:
            break
        score, token, name, decrease = best
        packet, h = options.pop(token)
        design.append(h)
        cov = cov - decrease
        remaining -= len(packet)
        usage[name] += 1
        past.add(token)
        selected.append(
            dict(
                component=name,
                mode=packet[0].mode,
                group=packet[0].group,
                command_key=token,
                expected_gain_per_image=float(score),
                frames=len(packet),
            )
        )
        steps.extend(packet)
    detail = {}
    if axial != "off" and not history and P2 in eligible and (P2, "z_mm") in axes:
        detail["p2_axial"] = _swap_axial(axial, defaults, model, axes, x, params, initial_cov,
                                         design, selected, steps, past, factors, eligible, stop)
        if detail["p2_axial"]["status"] == "replaced":
            # The reserved axial slot may replace a packet allocated to another lens.
            limits[P2] = max(limits[P2], sum(r["component"] == P2 for r in selected))
    return steps, dict(
        prior_rows=prior["training_rows"],
        simulated_responses=model.calls,
        allocation=weight,
        packet_limits=limits,
        refit_only=refit_only,
        selected=selected,
        **detail,
    )
