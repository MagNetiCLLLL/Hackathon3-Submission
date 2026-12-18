"""Reduce camera counts to features. Metadata describing flux and dose is never consumed."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

from titan_app.calibration.calibration_fit import check_stop
from titan_app.calibration.calibration_measure import Sample
from titan_app.calibration.calibration_plan import Exposure, GUN
from titan_app.imaging.image_condenser import measure_image
from titan_app.imaging.image_diffraction import diffraction_measure, diffraction_steps
from titan_app.solvers.l3_compact import PREFIX, SELECTIVE, acquisition_step, single_steering, steering_plan
from titan_app.solvers.l1_review import validate_archive
from titan_app.solvers.steering_retry import _scaled
from titan_app.titan import Commands


def _cmd(record):
    c = record["commands"].copy()
    c["deflectors"] = {n: tuple(v) for n, v in c["deflectors"].items()}
    return Commands(**c)


def load_crop(folder, record, i):
    if record["file"] != f"{i:03}.npz":
        raise ValueError(f"Invalid frame name at {i}.")
    path = folder / record["file"]
    if sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"Checksum failed for image {i}.")
    with np.load(path, allow_pickle=False) as f:
        a, o, shape = f["image"], f["origin"], f["shape"]
    if (
        a.dtype != np.uint32
        or a.ndim != 2
        or o.shape != (2,)
        or shape.shape != (2,)
        or np.any(o < 0)
        or np.any(o + a.shape > shape)
        or not np.all(shape == 4096 // record["commands"]["binning"])
    ):
        raise ValueError(f"Invalid camera crop at frame {i}.")
    return a, o, shape


def _center(image, origin, shape, pitch):
    if not image.sum():
        return np.zeros(2)
    y, x = [
        a @ (np.arange(len(a)) + 0.5) / a.sum()
        for a in (image.sum(axis=1, dtype=float), image.sum(axis=0, dtype=float))
    ]
    return (np.array([x, y]) + origin[::-1] - shape[::-1] / 2) * [pitch, -pitch]


def verify_exposure(folder, meta):
    """Derive the paired exposure decision again from the archived unsteered beam."""
    if not meta.get("auto_exposure"):
        return
    from titan_app.solvers.exposure_policy import reference_rate

    if not meta.get("native_4k") and meta.get("sampling_policy") != SELECTIVE:
        raise ValueError("Missing native exposure reference.")
    if any(e["first"] == 2 and e["skipped"] for e in meta.get("steering_retries", [])):
        if meta.get("reference_rate") is not None:
            raise ValueError("Missing reference cannot set an exposure rate.")
        return
    i = next((i for i, f in enumerate(meta["frames"], 1) if f.get("plan_index", i) == 2), None)
    if i is None:
        raise ValueError("Missing native exposure reference.")
    ref = meta["frames"][i-1]
    if ref["commands"]["binning"] != 1:
        raise ValueError("The open-beam exposure reference must be native.")
    rate = reference_rate(*load_crop(Path(folder), ref, i), ref["commands"]["exposure_ms"])
    if ref["mode"] != "sample_out" or rate != meta.get("reference_rate") or "reference_rate" not in meta:
        raise ValueError("Exposure settings do not match the open reference.")


def _pair(first, second):
    r, t = first, second
    even = (r.y + t.y) / 2
    y = (r.y - t.y) / 2
    y[2] = even[2]
    sigma = np.hypot(r.sigma, t.sigma) / 2
    return _weighted(r, y, sigma, even[:2])


def _weighted(r, y, sigma, even):
    # A large-dose image still has a finite ray sample and a polynomial-map error.
    # The free column uses numerical pupil quadrature instead of the camera map.
    xy_floor = 0.055 + 0.00003 * np.linalg.norm(y[:2])
    rim_floor = 0.085 + 0.00020 * y[2]
    if any(r.cmd.deflectors[GUN]):
        xy_floor = max(0.17, xy_floor)
        rim_floor = max(0.18, 0.00045 * y[2])
    if y[2] < 1.2 * 14 * r.cmd.binning:
        sigma = np.hypot(sigma, [7.0, 7.0, 12.0])
    return replace(r, y=y, even=even, sigma=np.hypot(sigma, [xy_floor, xy_floor, rim_floor]))


def _unmatched(meta):
    """Exclude a lens setting when its opposite approach is absent or has a different drive."""
    if not meta.get("steering_retries"):
        return set()
    branches = {}
    for i, f in enumerate(meta["frames"], 1):
        if not f["branch"] or f["group"] in ("holdout", "c2_refine"):
            continue
        cmd = _cmd(f)
        key = (f["group"], f["mode"], f["sign"], tuple(sorted(cmd.lenses.items())),
               tuple(sorted(cmd.deflectors.items())), cmd.specimen, cmd.ht_volts, cmd.exposure_ms, cmd.binning)
        branches.setdefault(key, {1: [], -1: []})[f["branch"]].append(i)
    missing = set()
    for sides in branches.values():
        matched = min(len(sides[1]), len(sides[-1]))
        for indices in sides.values():
            missing.update(indices[matched:])
    return missing


def _usable_sweep(singles):
    return singles if len(singles) >= 3 and singles[0].branch == 0 else []


def illumination_prefix(folder, meta, stop=None):
    """Reduce the 39 illumination frames before committing to a steering plan."""
    frames = meta["frames"]
    if meta.get("steering_retries"):
        from titan_app.imaging.l3_recovery import validate_history
        validate_history(meta)
        if meta["requested"] != PREFIX:
            raise ValueError("Expected the complete L3 illumination sequence.")
        if not frames:
            return []
    elif len(frames) != PREFIX or meta["acquisitions"] != meta["start"] + PREFIX:
        raise ValueError("Expected the first 51 confirmed L3 images.")
    expected = steering_plan(_cmd(frames[0]), meta)
    missing = _unmatched(meta)
    singles = []
    for i, f in enumerate(frames, 1):
        logical = f.get("plan_index", i)
        if logical <= 12:
            continue
        check_stop(stop)
        cmd = _cmd(f)
        step = Exposure(f["group"], f["mode"], f["sign"], cmd, f["branch"])
        if ((not meta.get("steering_retries") and f["count"] != meta["start"] + i)
                or step != expected[logical - 1] or step.mode != "current"):
            raise ValueError(f"Unexpected illumination command at {i}.")
        if i not in missing:
            singles.append(_illumination(step, *load_crop(folder, f, i)))
    return _usable_sweep(singles) if meta.get("steering_retries") else singles


def _illumination(step, image, origin, shape):
    if np.any(origin <= 0) or np.any(origin + image.shape >= shape):
        raise ValueError("The illumination probe is clipped.")
    return measure_image(step.commands, step.branch, image)


def anchor_observations(folder, meta, stop=None):
    """Publish the rising-branch comparison without waiting for the full first fit."""
    from titan_app.imaging.pupil_image import measure_pupil

    observations = []
    rising = range(PREFIX + 1, PREFIX + 2 * len(meta["anchor_order"]) + 1, 2)
    for i, frame in enumerate(meta["frames"], 1):
        if frame.get("plan_index", i) not in rising:
            continue
        check_stop(stop)
        info = {k: frame[k] for k in ("group", "mode", "sign", "branch")}
        image, origin, shape = load_crop(folder, frame, i)
        try:
            y, _ = measure_pupil(image, origin, shape, frame["commands"]["binning"])
            info.update(x_um=float(y[0]), y_um=float(y[1]), radius_um=float(y[2]))
        except ValueError as exc:
            info.update(rejected=str(exc))
        observations.append(dict(info, index=i))
    return observations


def expected_steps(m):
    """Reconstruct the requested base sequence before any camera misses."""
    defaults = _cmd(m["frames"][0])
    expected = steering_plan(defaults, m)
    recovered = bool(m.get("steering_retries"))

    def follows(group):
        if recovered:
            return (any(f["group"] == group for f in m["frames"])
                    or any(e["group"] == group for e in m["steering_retries"]))
        return len(m["frames"]) > len(expected) and m["frames"][len(expected)]["group"] == group

    if follows("diffraction"):
        expected.extend(diffraction_steps(defaults))
    if follows("radius"):
        from titan_app.imaging.image_radius import radius_steps

        expected.extend(acquisition_step(s, m) for s in radius_steps(defaults))
    if (m["requested"] if recovered else len(m["frames"])) < len(expected):
        raise ValueError("Truncated acquisition plan.")
    for event in m.get("steering_retries", []):
        if event["first"] <= len(expected):
            original = expected[event["first"] - 1]
            steered = any(any(xy) for xy in original.commands.deflectors.values())
            size = 2 if steered and not (m.get("compact") and single_steering(original)) else 1
            if (original.group != event["group"] or original.sign != 1
                    or size != event["size"] or event["steered"] != steered):
                raise ValueError("Inconsistent L3 retry commands.")
    return expected


def read_images(folder, stop=None, *, metadata=None, ascending_only=()):
    """Optionally exclude falling target frames before even measuring a pupil."""
    from titan_app.imaging.pupil_image import measure_pupil

    folder = Path(folder)
    m = metadata if metadata is not None else json.loads((folder / "experiment.json").read_bytes())
    validate_archive(m, m)
    if m["version"] != 4 or m["level"] != "L3" or not m["frames"]:
        raise ValueError("Expected a complete image-only L3 archive.")
    verify_exposure(folder, m)
    expected = expected_steps(m)
    recovered = bool(m.get("steering_retries"))
    missing = _unmatched(m)
    measured, pairs, singles, diffraction = [], [], [], []
    def isolated(cmd):
        return any(cmd.lenses[name] for name in ascending_only)

    pending = None
    for i, f in enumerate(m["frames"], 1):
        check_stop(stop)
        cmd = _cmd(f)
        if m.get("native_4k") and (cmd.binning != 1 or f["pixel_size_m"] != 14e-6):
            raise ValueError(f"Incorrect native detector sampling at frame {i}.")
        step = Exposure(f["group"], f["mode"], f["sign"], cmd, f["branch"])
        if m.get("sampling_policy") and (acquisition_step(step, m) != step
                                         or f["pixel_size_m"] != 14e-6 * cmd.binning):
            raise ValueError(f"Incorrect selective detector sampling at frame {i}.")
        logical = f.get("plan_index", i) if recovered else i
        if logical <= len(expected):
            scale = f.get("drive_scale", 1.) if recovered else 1.
            if step != _scaled(expected[logical - 1], scale):
                raise ValueError(f"Unexpected base command at {i}.")
        elif f["group"] == "c2_refine" and m.get("refine_c2"):
            if pending is not None:
                raise ValueError("Unpaired steering before C2 refinement.")
        elif f["group"] not in ("adaptive", "zoom"):
            raise ValueError(f"Unexpected refinement group at {i}.")
        if isolated(cmd) and (step.branch != 1 or f.get("normalisation") != 1):
            measured.append(dict(index=i, group=step.group, mode=step.mode, sign=step.sign,
                                 branch=step.branch, counts=None, rejected="Reserved lens history"))
            continue
        a, o, shape = load_crop(folder, f, i)
        xy = _center(a, o, shape, 14 * cmd.binning)
        info = dict(
            index=i,
            group=step.group,
            mode=step.mode,
            sign=step.sign,
            branch=step.branch,
            x_um=float(xy[0]),
            y_um=float(xy[1]),
            counts=int(a.sum()),
            radius_um=0.0,
        )
        measured.append(info)
        if i in missing and not isolated(cmd):
            info.update(rejected="No matching lens approach at this drive")
            continue
        if step.group in ("baseline", "c2_refine"):
            continue
        if step.mode == "current":
            s = _illumination(step, a, o, shape)
            info.update(radius_um=float(s.radius_um))
            singles.append(s)
            continue
        if step.group == "radius":
            from titan_app.imaging.image_radius import radius_measure

            obs = radius_measure(cmd, step.branch, a, o, shape)
            if obs is not None:
                info.update(radius_um=float(obs.y[2]))
                pairs.append(obs)
            else:
                info.update(rejected="No reliable centred pupil")
            continue
        if step.group == "diffraction":
            spot = diffraction_measure(cmd, step.branch, a, o, shape)
            if spot is not None:
                info.update(satellite_um=float(spot.y[2]))
            else:
                info.update(rejected="Missing or clipped diffraction orders")
            if isolated(cmd):
                if spot is not None:
                    pairs.append(spot)
            else:
                diffraction.append(spot)
            continue
        try:
            y, sd = measure_pupil(a, o, shape, cmd.binning)
            info.update(x_um=float(y[0]), y_um=float(y[1]), radius_um=float(y[2]))
            sample = Sample(step.group, step.mode, cmd, step.branch, y, sd, np.zeros(2), 0.0)
        except ValueError as exc:
            if step.group not in ("adaptive", "zoom", "anchor", "holdout", "gun_sweep"):
                raise
            info.update(rejected=str(exc))
            sample = None
        if m.get("compact") and single_steering(step):
            if sample is not None:
                pairs.append(_weighted(sample, y, sd, None))
            continue
        if step.sign == 1 and pending is None:
            pending = (step, sample)
        elif step.sign == -1 and pending:
            first, initial = pending
            reverse = replace(cmd, deflectors={n: (-x, -y) for n, (x, y) in cmd.deflectors.items()})
            if first != replace(step, sign=1, commands=reverse):
                raise ValueError(f"Unmatched steering pair at frame {i}.")
            if sample and initial:
                pairs.append(_pair(initial, sample))
            pending = None
        else:
            raise ValueError(f"Bad steering order at frame {i}.")
    if pending or len(diffraction) % 2:
        raise ValueError("Missing member of a response pair.")

    # Discard both directions when one half is unusable. Keep diagnostics for all images.
    def key(r):
        return (r.group, r.mode, tuple(sorted(r.cmd.lenses.items())), tuple(sorted(r.cmd.deflectors.items())))

    both = {key(r) for r in pairs if r.branch > 0} & {key(r) for r in pairs if r.branch < 0}
    pairs = [r for r in pairs if r.branch == 0 or r.group == "holdout" or isolated(r.cmd) or key(r) in both]
    for a, b in zip(diffraction[::2], diffraction[1::2]):
        if a is not None and b is not None:
            pairs.extend([a, b])
    return m, measured, pairs, _usable_sweep(singles) if recovered else singles
