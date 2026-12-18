"""Optional L3 feedback from a magnified pupil and two C2 focus measurements."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from titan_app.calibration import c2_focus
from titan_app.calibration import c2_joint
from titan_app.calibration import c2_projection
from titan_app.calibration.calibration_current import _AXES
from titan_app.calibration.calibration_fit import check_stop
from titan_app.calibration.calibration_optics import Optics
from titan_app.calibration.calibration_plan import AP, C1, C2
from titan_app.imaging.image_reduction import _center, _cmd, load_crop
from titan_app.solvers.l1_protocol import write_json
from titan_app.solvers.l1_review import validate_archive
from titan_app.training.l3_allocation import apply_intervals


def _params(sub):
    return {n: {k: float(v[0]) for k, v in p.items()} for n, p in sub["estimates"].items()}


def _model(meta):
    model = Optics(meta["nominal"])
    model.rs.rtol = 1.e-10
    return model


def packets(focus, zoom, remaining):
    """Reserve one complete two-plane experiment before allocating optional images."""
    if not focus or remaining < 12:
        return []
    blocks = []
    if zoom and remaining >= 16:
        blocks.append(zoom)
        remaining -= 4
    full = [*focus, c2_focus.mirrored(focus[0])]
    if len(focus) == 1:
        full.extend([focus[0], c2_focus.mirrored(focus[0])])
    return blocks + full[:remaining // 12]


def base_count(meta):
    """Actual exposure counter before the optional C2 suffix, including earlier misses."""
    kept = sum(f["group"] == c2_focus.GROUP for f in meta["frames"])
    discarded = sum(e["after"] - e["before"] for e in meta.get("steering_retries", [])
                    if e["group"] == c2_focus.GROUP)
    return meta["acquisitions"] - kept - discarded


def extend(camera):
    """Append a counted suffix after the existing fit and final gun correction."""
    check_stop(camera.stop)
    meta = camera.m
    if (not meta.get("refine_c2") or any(f["group"] == c2_focus.GROUP for f in meta["frames"])
            or any(e["group"] == c2_focus.GROUP for e in meta.get("steering_retries", []))):
        raise ValueError("The C2 stage requires an opted-in, unrefined acquisition.")
    sub = json.loads((camera.path / "submission.json").read_bytes())
    validate_archive(meta, sub)
    if camera.progress:
        camera.progress(0, 1, "L3 / designing C2 projection and crossover measurements")
    with threadpool_limits(limits=1, user_api="blas"):
        focus, zoom = [], []
        if camera.remaining >= 12:
            params = _params(sub)
            model = _model(meta)
            try:
                focus = c2_focus.plan(model, camera.defaults, params, camera.stop)
                if focus and camera.remaining >= 16:
                    zoom, meta["projection_design"] = c2_projection.plan(model, camera.defaults, params, camera.stop)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                meta["c2_planning_warning"] = str(exc)
        blocks = packets(focus, zoom, camera.remaining)
        reserve = sum(map(len, blocks))
        try:
            for block in blocks:
                reserve -= len(block)
                camera.reserve = reserve
                camera.capture(block, "Magnified C2 pupil" if len(block) == 4 else "C2 two-plane wobble")
        finally:
            camera.reserve = 0
        camera.finish()
        return finalize(camera.path, meta, stop=camera.stop, progress=camera.progress)


def _check_packet(block, native=False):
    """Require matched directions, the same open reference and no unknown controls."""
    modes = [f["mode"] for f in block]
    if native and any(_cmd(f).binning != 1 for f in block):
        raise ValueError("Native C2 refinement requires unbinned camera frames.")
    if modes == ["projection"] * 4:
        if [f["branch"] for f in block] != [1, 1, -1, -1]:
            raise ValueError("Unmatched projection directions.")
        if [_cmd(f) for f in block[:2]] != [_cmd(f) for f in block[2:]]:
            raise ValueError("Inconsistent projection commands.")
        return
    if modes != ["open", "grating", "open", "grating", "split", "split"] * 2:
        raise ValueError("Incomplete or unordered C2 focus block.")
    c1 = _cmd(block[0]).lenses[C1]
    for i, f in enumerate(block):
        cmd = _cmd(f)
        shift = cmd.deflectors[c2_focus.STEER][0]
        expected = c2_focus.command(cmd, c1, cmd.lenses[C2], shift, f["mode"] == "grating")
        if native:
            expected = replace(expected, binning=1)
        if (cmd != expected or not 0 < cmd.lenses[C2] < 2 or f["branch"] != (1 if i < 6 else -1)
                or c1 not in (0., 1.25, 1.85) or not np.isfinite(shift) or abs(shift) > .05
                or bool(shift) != (f["mode"] == "split")):
            raise ValueError("Incompatible C2 wobble controls.")
        if f["mode"] == "grating" and replace(cmd, specimen=False) != _cmd(block[i-1]):
            raise ValueError("Grating and open reference do not match.")


def _layout(meta):
    """Keep incomplete packets for review, never pair their images with another packet."""
    frames = meta["frames"]
    start = next((i for i, f in enumerate(frames) if f["group"] == c2_focus.GROUP), len(frames))
    if any(f["group"] != c2_focus.GROUP or f["sign"] != 1 for f in frames[start:]):
        raise ValueError("C2 refinement must be a contiguous final series.")
    missing = {e["first"] for e in meta.get("steering_retries", [])
               if e["skipped"] and e["group"] == c2_focus.GROUP}
    excluded = set()
    if missing:
        for block in meta.get("rounds", []):
            first = block.get("first", block["start"] + 1)
            size = block.get("requested", block["count"])
            slots = range(first, first + size)
            lost = missing.intersection(slots)
            if not lost:
                continue
            indices = range(block["start"], block["start"] + block["count"])
            if (size not in (4, 12) or indices.start < start or indices.stop > len(frames)
                    or [frames[i].get("plan_index", i + 1) for i in indices] != [i for i in slots if i not in lost]):
                raise ValueError("Invalid C2 recovery block.")
            if meta.get("native_4k") and any(_cmd(frames[i]).binning != 1 for i in indices):
                raise ValueError("Native C2 refinement requires unbinned camera frames.")
            excluded.update(indices)
            missing -= lost
        if missing:
            raise ValueError("Missing C2 recovery block.")
    kept = [f for i, f in enumerate(frames[start:], start) if i not in excluded]
    i = 0
    while i < len(kept):
        size = 4 if kept[i]["mode"] == "projection" else 12
        _check_packet(kept[i:i+size], meta.get("native_4k", False))
        i += size
    return start, excluded


def _suffix(meta):
    return _layout(meta)[0]


def reduce_frames(folder, meta, model, params, stop=None, *, layout=None):
    """Reduce new frames directly from the verified raw counts, also on replay."""
    start, excluded = layout if layout is not None else _layout(meta)
    measurements, rows = [], []
    reference = None
    for i, frame in enumerate(meta["frames"][start:], start+1):
        check_stop(stop)
        a, o, shape = load_crop(folder, frame, i)
        cmd, mode, b = _cmd(frame), frame["mode"], frame["branch"]
        xy = _center(a, o, shape, 14. * cmd.binning)
        rec = dict(index=i, group=c2_focus.GROUP, mode=mode, branch=b, sign=1,
                   x_um=float(xy[0]), y_um=float(xy[1]), counts=int(a.sum()), radius_um=0.)
        measurements.append(rec)
        if i - 1 in excluded:
            rec["rejected"] = "Incomplete C2 block after camera retries"
            reference = None
            continue
        if mode == "open":
            ok = (a.size and a.max() < np.iinfo(np.uint32).max and np.all(o > 0)
                  and np.all(o + a.shape < shape))
            reference = rec["counts"] if ok else None
            if not reference:
                rec["rejected"] = "Missing or clipped reference"
            continue
        if mode == "projection":
            result = c2_projection.measure(model, cmd, params, b, a, o, shape)
            row = c2_joint.Observation(mode, cmd, b, *result) if result is not None else None
            if row:
                rec["radius_um"] = row.observed
        else:
            row = c2_joint.measure(mode, cmd, b, a, o, shape, reference)
            reference = None
            if row:
                rec["fraction"] = row.observed
        if row is None:
            rec["rejected"] = "No reliable C2 measurement"
        else:
            rec["fit_index"] = len(rows)
            rows.append(row)
    return measurements, rows


def _accept(nominal, params, info, old_sd):
    from mlm3.column_oracle.score import prior_sigma

    for n, k in _AXES:
        ref = nominal[n]
        low, high = (.0005, .005) if k == "hysteresis" else (
            ref[k] - 2.5 * prior_sigma(k, ref), ref[k] + 2.5 * prior_sigma(k, ref))
        if not low <= params[n][k] <= high:
            return "C2 candidate outside the public design limits."
    if not info["correction_norm"] <= 8.:
        return "Update outside the local covariance range."
    if not info["final_norm"] < info["initial_norm"]:
        return "No reduction of the image residual."
    if not np.median(np.abs(info["final_residuals"])) < 2.5:
        return "Inconsistent two-plane response."
    if not 0. < info["aperture_sd_um"] < .9 * old_sd:
        return "Little information on aperture height."
    return None


def finalize(folder, meta, *, stop=None, progress=None, exclude=None):
    """Condition on the C2 suffix without reusing its frames as initial fit data."""
    folder = Path(folder)
    sub = json.loads((folder / "submission.json").read_bytes())
    diag = json.loads((folder / "diagnostics.json").read_bytes())
    validate_archive(meta, meta)
    if not meta.get("refine_c2") or sub["seed"] != meta["seed"] or sub["level"] != "L3":
        raise ValueError("Expected a corresponding L3 C2 refinement archive.")
    if "c2_refinement" in diag:
        validate_archive(meta, sub)
        return sub
    first, excluded = _layout(meta)
    before = base_count(meta)
    if sub["acquisitions"] not in (before, meta["acquisitions"]) or len(diag["frames"]) not in (
        first, len(meta["frames"])
    ):
        raise ValueError("C2 series is not attached to the fitted camera archive.")
    sub["acquisitions"] = meta["acquisitions"]
    validate_archive(meta, sub)
    params = _params(sub)
    info = dict(accepted=False, frames=len(meta["frames"])-first,
                initial_z_mm=params[AP]["z_mm"], base_count=before,
                reason="Not enough budget or no matched crossover settings.")
    if any(e["skipped"] and e["group"] == c2_focus.GROUP for e in meta.get("steering_retries", [])):
        info["reason"] = "Incomplete C2 block after camera retries."
    if info["frames"]:
        check_stop(stop)
        if progress:
            progress(0, 1, "L3 / refining C1, C2 and aperture height")
        model = _model(meta) if info["frames"] > len(excluded) else None
        measurements, rows = reduce_frames(folder, meta, model, params, stop, layout=(first, excluded))
        diag["frames"][first:] = measurements
        info["modes"] = [r.mode for r in rows]
        if model is not None:
            info["reason"] = "Insufficient measurements on both hysteresis branches."
        coverage = {(r.mode, r.branch) for r in rows}
        if all((m, b) in coverage for m in ("grating", "split") for b in (1, -1)):
            try:
                new, sd, stats = c2_joint.fit(model, params, diag["upstream"], rows, stop, exclude=exclude)
                if not np.all(np.isfinite(sd) & (sd > 0)):
                    raise ValueError("Invalid C2 covariance.")
                info.update(stats)
                reason = _accept(meta["nominal"], new, stats, diag["unscaled_sigma"][AP+".z_mm"] * 1000)
                if reason is None:
                    # Projector parameters are nuisance variables in this local fit.
                    # Preserve the full-column solution for all downstream components.
                    for (name, key), uncertainty in zip(_AXES, sd, strict=True):
                        sub["estimates"][name][key][0] = new[name][key]
                        diag["unscaled_sigma"][name+"."+key] = float(uncertainty)
                    info.update(accepted=True, reason="Two-plane response improved.")
                else:
                    info["reason"] = reason
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                info["reason"] = f"Unreliable optical response: {exc}"
    info["final_z_mm"] = sub["estimates"][AP]["z_mm"][0]
    if exclude is not None:
        info["excluded_training_seed"] = exclude
    diag["c2_refinement"] = info
    check_stop(stop)
    write_json(folder / "diagnostics.json", diag)
    write_json(folder / "submission.json", sub)
    return apply_intervals(folder)
