"""L3 joint proposals from all-off and low-field images.

A small polynomial emulator of a separate public emtwin column synthesizes a
Sobol bank. The inverse is local and conditional. A single radius and fluence
cannot identify the complete column. Parameters not probed retain their
published priors. Pooled practice statistics calibrate the hysteresis
proposals and the detector count rate. No live challenge session is needed.
"""

import argparse
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from itertools import combinations_with_replacement
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.spatial import cKDTree
from scipy.stats import qmc
from threadpoolctl import threadpool_limits

from .calibration_plan import ALL, AP, GUN, STEER, Plan
from environment import HERE
from .l3_practice import practice_prior
from .column_types import Commands


DEFAULT_MODEL = HERE / "models" / "l3_prior.npz"
COILS = (*STEER, GUN)
AXES = (
    [(n, k) for n in ALL for k in ("z_mm", "half_width_mm", "gain", "hysteresis")]
    + [(n, k) for n in COILS for k in ("z_mm", "gain_mT_per_unit", "rotation_deg")]
    + [(AP, "z_mm")]
)
REVISION = 2


def _design_id(nominal):
    design = {
        k: {n: round(v, 10) if isinstance(v, float) else v for n, v in nominal[k].items()}
        for k in (*ALL, *COILS, AP)
    }
    inputs = [REVISION, design, AXES, vars(practice_prior())]
    return sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def _units(nominal):
    from .public_design import prior_sigma

    prior = practice_prior()
    center = np.array([prior.mean if k == "hysteresis" else nominal[n][k] for n, k in AXES])
    scale = np.array([prior.sd if k == "hysteresis" else prior_sigma(k, nominal[n]) for n, k in AXES])
    return center, scale


def _pack(x):
    values = {}
    for (n, k), v in zip(AXES, x, strict=True):
        values.setdefault(n, {})[k] = float(v)
    return values


def _design(count, ndim, key):
    seq = qmc.Sobol(ndim, scramble=True, seed=key)
    return seq.random_base2((count - 1).bit_length())[:count]


def _draw(count, key):
    u = _design(count, len(AXES), key)
    x = ndtri(ndtr(-2.5) + u * (1.0 - 2.0 * ndtr(-2.5)))
    # Independent synthetic samples from the smoothed pooled practice CDF.
    prior = practice_prior()
    cdf = (np.arange(len(prior.bins)) + 0.5) / len(prior.bins)
    h = slice(3, 4 * len(ALL), 4)
    x[:, h] = (np.interp(u[:, h], cdf, prior.bins) - prior.mean) / prior.sd
    return x


@lru_cache(None)
def _monomials(ndim):
    return tuple(np.asarray(list(combinations_with_replacement(range(ndim), i))).T for i in (2, 3))


def _basis(x):
    basis = [np.ones((len(x), 1)), x]
    for block in _monomials(x.shape[1]):
        a = x[:, block[0]].copy()
        for indices in block[1:]:
            a *= x[:, indices]
        basis.append(a)
    return np.column_stack(basis)


def _inputs(x, center, scale):
    # Fold the branch fraction into the gain at the all-one reference.
    out = x[:, [0, 1, 2, 4, 5, 6, -1]].copy()
    for j, i in ((2, 2), (5, 6)):
        out[:, j] += (center[i] / scale[i] + x[:, i]) * (center[i + 1] + scale[i + 1] * x[:, i + 1])
    return out


def _regress(x, y, test_x, test_y):
    coef = np.linalg.lstsq(_basis(x), y, rcond=1.0e-11)[0]
    errors = _basis(test_x) @ coef - test_y
    return coef, np.sqrt((errors**2).mean(axis=0))


def _forward_training(nominal, defaults):
    from .calibration_optics import Optics

    model = Optics(nominal)
    layout = Plan(defaults)
    layout.base()
    off = layout.steps[1].commands
    on = replace(off, lenses=dict.fromkeys(off.lenses, 1.0))
    drifts = {s.group: s.commands for s in layout.steps if s.mode == "drift" and s.sign > 0}
    center, scale = _units(nominal)

    def field_area(cmd, params):
        model.apply(cmd, params, 1)
        matrix, _ = model.rs._paraxial_map(model.scope.source.z, model.elements[AP].z)
        return abs(np.linalg.det(matrix[:2, 2:]))

    # Off-axis steering is disabled. The diameter of the C2 aperture is fixed.
    # The source-angle area is inversely proportional to the transfer determinant.
    z = np.linspace(-2.5, 2.5, 41)
    area, rim = [], []
    for zi in z:
        values = {AP: {"z_mm": center[-1] + zi * scale[-1]}}
        area.append(field_area(off, values))
        rays = model.rs.point_source_rays(AP, n_grid=1, n_rim=4, fill=1 / 0.999)
        # Average the same launch over the linear chromatic calibration
        # range of the public transfer model. Curvature shifts its intercept.
        dE = 20.0 + 3.0 * model.scope.source.energy_spread / 2.3548
        probe = model.Rays(
            rays.z0, np.tile(rays.states[-1], (3, 1)), np.array([0.0, -dE, dE]), np.ones(3), np.zeros((3, 2))
        )
        p, live = model.rs.trace(probe, planes=model.plane, apertures=False).at("camera")
        if not live.all():
            raise ValueError("Clipped independent reference beam.")
        rim.append(np.linalg.norm((4.0 * p[0, :2] + p[1, :2] + p[2, :2]) / 6.0) * 1.0e6)

    # The leading flux dependencies reside upstream. Leave the C3 fringe in
    # the teacher and treat its small unmodelled variation as prediction error.
    x = np.vstack((_draw(2048, 731), _draw(512, 803)))
    root_flux = np.asarray(
        [np.sqrt(field_area(on, _pack(center + row * scale)) / np.interp(row[-1], z, area)) for row in x]
    )
    data = _inputs(x, center, scale)
    coeff, rmse = _regress(data[:2048], root_flux[:2048], data[2048:], root_flux[2048:])

    # One response curve per coil. Use gain, steering plane and aperture
    # height. Rotational symmetry gives the two measured image components.
    inputs = np.vstack([5.0 * _design(128, 3, 522) - 2.5, 5.0 * _design(32, 3, 570) - 2.5])
    vectors = []
    for g, dz, ap in inputs:
        params = {AP: {"z_mm": center[-1] + ap * scale[-1]}}
        row = []
        for n in COILS:
            i = AXES.index((n, "z_mm"))
            params[n] = dict(
                nominal[n], z_mm=center[i] + dz * scale[i], gain_mT_per_unit=center[i + 1] + g * scale[i + 1]
            )
            row.append(np.linalg.norm(model.predict(drifts[n], params)[:2]))
        vectors.append(row)
    vals = np.asarray(vectors)
    drift, drift_error = _regress(inputs[:128], vals[:128], inputs[128:], vals[128:])
    trained = dict(
        flux=coeff,
        flux_rmse=np.asarray(rmse),
        drift=drift,
        drift_rmse=drift_error,
        ap_offset=z,
        rim_um=np.array(rim),
        center=center,
        scale=scale,
        design_id=np.asarray(_design_id(nominal)),
    )
    return trained, (x[2048:], root_flux[2048:])


def _synthetic(x, trained, rng):
    """Model the edge radius and the square root of normalized integrated counts."""
    flux = np.empty(len(x))
    for i in range(0, len(x), 4096):
        a = _inputs(x[i : i + 4096], trained["center"], trained["scale"])
        flux[i : i + len(a)] = _basis(a) @ trained["flux"]
    r = np.interp(x[:, -1], trained["ap_offset"], trained["rim_um"])
    flux += rng.normal(size=len(x)) * max(float(trained["flux_rmse"]), 0.001)
    return np.column_stack([r + rng.normal(scale=0.04, size=len(x)), flux])


def _new_bank(trained, count):
    rng = np.random.default_rng(3535)
    x = _draw(count, 31337)
    features = _synthetic(x, trained, rng)
    return x, features, cKDTree(features / [0.08, 0.06])


def _condition(bank, obs):
    """Locally regress the conditional means and retain joint residual draws."""
    x, features, tree = bank
    dx, indices = tree.query(obs / [0.08, 0.06], k=min(512, len(features)))
    weights = np.exp(-2.0 * (dx / max(dx[-1], 1.0e-7)) ** 2)
    weights /= weights.sum()
    f = features[indices] - obs
    basis = np.column_stack([np.ones(len(f)), f])
    part = np.array([0, 1, 2, 4, 5, 6, len(AXES) - 1])
    xtw = basis.T * weights
    beta = np.linalg.solve(xtw @ basis + np.diag([0.0, 1.0e-8, 1.0e-8]), xtw @ x[indices][:, part])
    rows = x[indices].copy()
    rows[:, part] = np.clip(rows[:, part] - f @ beta[1:], -2.5, 2.5)
    # All unobserved coordinates retain the prior median and dispersion.
    mu = np.zeros(len(AXES))
    sigma = np.full(
        len(AXES), np.sqrt(1.0 - 5.0 * np.exp(-(2.5**2) / 2) / np.sqrt(2.0 * np.pi) / (2.0 * ndtr(2.5) - 1.0))
    )
    sigma[3 : 4 * len(ALL) : 4] = 1.0
    mu[part] = weights @ rows[:, part]
    sigma[part] = np.sqrt(weights @ (rows[:, part] - mu[part]) ** 2)
    if dx[0] > 3.0:
        # Avoid overconfidence on a reference far outside the supported region.
        sigma[part] = np.maximum(sigma[part], 0.5)
    return rows, weights, mu, sigma, float(dx[0])


def _invert_drift(model, rows, amplitudes, angles, noise):
    # Preserve the gain/position ridge. One drift image alone cannot separate
    # these two coordinates. Move on the ridge for every proposed location.
    n = len(rows)
    for j, name in enumerate(COILS):
        i = AXES.index((name, "z_mm"))
        delta = max(float(model["drift_rmse"][j]), 0.20 if name == GUN else 0.15)
        target = amplitudes[j] + noise[j, 0] * delta
        lo, hi = np.full(n, -2.5), np.full(n, 2.5)
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            pred = _basis(np.column_stack([mid, rows[:, i], rows[:, -1]])) @ model["drift"][:, j]
            lo = np.where(pred < target, mid, lo)
            hi = np.where(pred >= target, mid, hi)
        rows[:, i + 1] = 0.5 * (lo + hi)
        angle = angles[j] + np.rad2deg(noise[j, 1] * delta / amplitudes[j])
        rows[:, i + 2] = np.clip((angle - model["center"][i + 2]) / model["scale"][i + 2], -2.5, 2.5)


def _images(folder, stage):
    """Read only the signed drift pairs and the unsteered specimen-out exposure."""
    from .image_condenser import measure_image
    from .l1_measure import marginal

    path = Path(folder)
    with (path / "experiment.json").open(encoding="utf-8") as stream:
        records = json.load(stream)["frames"]
    # The learned drift inverse assumes a fixed excitation. Recovered pairs
    # enter the physical fit with their true drive, not this fixed-drive prior.
    if stage == "drift" and any(
            s["mode"] == "drift" and (s.get("drive_scale", 1.) != 1. or s.get("blank")) for s in records):
        stage = "reference"
    drift = {}
    reference = None
    for i, s in enumerate(records, 1):
        if s["mode"] != "sample_out" and (stage != "drift" or s["mode"] != "drift"):
            continue
        file = path / f"{i:03}.npz"
        if file.name != s["file"] or sha256(file.read_bytes()).hexdigest() != s["sha256"]:
            raise ValueError("Invalid reference archive or checksum.")
        cmd = Commands(**s["commands"])
        with np.load(file, allow_pickle=False) as data:
            a, origin, shape = data["image"], data["origin"], data["shape"]
        if (
            a.ndim != 2
            or not a.size
            or not a.sum()
            or np.any(origin <= 0)
            or np.any(origin + a.shape >= shape)
            or np.any(shape != 4096 // cmd.binning)
            or any(cmd.lenses.values())
            or cmd.specimen
            or cmd.ht_volts
        ):
            raise ValueError("Expected an unclipped all-off open-beam reference.")
        if s["mode"] == "sample_out":
            measurement = measure_image(cmd, 0, a)
            reference = np.array(
                [measurement.radius_um, np.sqrt(measurement.counts / (cmd.exposure_ms * practice_prior().counts_per_ms))]
            )
            if stage == "reference":
                break
        else:
            n, sign = s["group"], s["sign"]
            drive = 0.35 if n == GUN else 7.0
            if (
                n not in COILS
                or sign not in (-1, 1)
                or tuple(cmd.deflectors[n]) != (sign * drive, 0.0)
                or any(any(pair) for m, pair in cmd.deflectors.items() if m != n)
            ):
                raise ValueError("Drift controls do not match the prior calibration.")
            xy = np.array([marginal(a.sum(axis=k))[0] for k in (0, 1)])
            xy = (xy + origin[::-1] - shape[::-1] / 2) * np.array([1.0, -1.0]) * (14.0 * cmd.binning)
            drift[n, sign] = complex(*xy)
            if len(drift) == 2 * len(COILS):
                break
    if reference is None or (stage == "drift" and len(drift) != 2 * len(COILS)):
        raise ValueError("The requested reference images are missing.")
    paired = np.asarray([0.5 * (drift[n, 1] - drift[n, -1]) for n in COILS]) if drift else None
    if paired is not None and np.any(np.abs(paired) < 1.0):
        raise ValueError("The drift signal is too small for this prior.")
    return reference, paired


@lru_cache(maxsize=1)
def _load(path, modified_ns):
    with np.load(path, allow_pickle=False) as ar:
        model = dict(ar)
    return model, _new_bank(model, int(model["training_rows"]))


def predict_prior(nominal, folder=None, *, n=64, stage="reference"):
    """Return physical proposals and uncertainty, independent of the challenge seed.

    With no archive the distribution is unconditional. The reference stage
    requires one all-off open-beam image. Drift adds five known coil pairs.
    The centre is a conditional mean, not necessarily a consistent single draw.
    """
    if stage not in ("reference", "drift") or not 1 <= n <= 512:
        raise ValueError("Use reference or drift and 1 to 512 candidates.")
    center, scale = _units(nominal)
    features = {}
    with threadpool_limits(limits=1, user_api="blas"):
        if folder is None:
            rows = _draw(n, 187)
            mu, sigma = np.zeros_like(center), np.full_like(center, 0.9546)
            sigma[3 : 4 * len(ALL) : 4] = 1.0
            stage, count = "unconditional", 0
        else:
            model, bank = _load(DEFAULT_MODEL, DEFAULT_MODEL.stat().st_mtime_ns)
            if str(model["design_id"]) != _design_id(nominal) or not np.allclose(scale, model["scale"]):
                raise ValueError("Incompatible column. Regenerate the model with python l3_prior.py.")
            ref, vec = _images(folder, stage)
            if vec is None:
                stage = "reference"
            rows, w, mu, sigma, dmin = _condition(bank, ref)
            features.update(
                rim_um=float(ref[0]), normalized_counts=float(ref[1] ** 2), nearest_scaled_distance=dmin
            )
            count = len(bank[0])
            if vec is not None:
                lengths, angles = np.abs(vec), np.angle(vec, deg=True)
                features["drift_um"] = {
                    k: [float(z.real), float(z.imag)] for k, z in zip(COILS, vec, strict=True)
                }
                noise = np.random.default_rng(9411).normal(size=(len(COILS), 2, len(rows)))
                _invert_drift(model, rows, lengths, angles, noise)
                for name in COILS:
                    i = AXES.index((name, "z_mm"))
                    sel = slice(i + 1, i + 3)
                    mu[sel] = w @ rows[:, sel]
                    sigma[sel] = np.maximum(np.sqrt(w @ (rows[:, sel] - mu[sel]) ** 2), 1.0e-4)
            # Sample without replacement to avoid redundant candidate simulations.
            chosen = np.random.default_rng(432).choice(len(w), size=n, p=w, replace=False)
            rows = rows[chosen]
    return dict(
        stage=stage,
        features=features,
        center=_pack(center + scale * mu),
        sigma=_pack(scale * sigma),
        candidates=[_pack(center + scale * y) for y in rows],
        training_rows=count,
    )


def _metrics(model, count, validation):
    # Independent Sobol teacher evaluations test the intensity emulator.
    x, flux = validation
    rng = np.random.default_rng(96)
    features = _synthetic(x, model, rng)
    features[:, 1] = flux + rng.normal(scale=0.001, size=len(x))
    bank = _new_bank(model, count)
    pred = np.array([_condition(bank, obs)[2] for obs in features])
    report = dict(
        heldout_physical_evaluations=len(x),
        synthetic_rows=count,
        rms_sqrt_flux=float(model["flux_rmse"]),
        drift_rms_um=dict(zip(COILS, model["drift_rmse"].tolist(), strict=True)),
    )
    # Separately check inverse stability on four disjoint synthetic folds.
    points, y, _ = bank
    errs = []
    for valid in np.array_split(rng.permutation(count), 4):
        keep = np.ones(count, dtype=bool)
        keep[valid] = False
        fit = points[keep], y[keep], cKDTree(y[keep] / [0.08, 0.06])
        subset = valid[:256]
        errs.extend(_condition(fit, y[i])[2] - points[i] for i in subset)
    report.update(cv_folds=4, cv_scored_rows=len(errs))
    for j in [0, 1, 2, 4, 5, 6, -1]:
        n, k = AXES[j]
        report[f"{n}.{k}"] = dict(
            nominal_rmse_prior_sd=float(np.sqrt(np.mean(x[:, j] ** 2))),
            conditioned_rmse_prior_sd=float(np.sqrt(np.mean((x[:, j] - pred[:, j]) ** 2))),
            cv_rmse_prior_sd=float(np.sqrt(np.mean(np.array(errs)[:, j] ** 2))),
        )
    return report


def train(count=65536, path=DEFAULT_MODEL):
    """Train the compact prior from public design inputs, with no camera calls."""
    from free_model import FreeModel

    if not 4096 <= count <= 100000:
        raise ValueError("Choose 4,096 to 100,000 synthetic columns.")
    with threadpool_limits(limits=1, user_api="blas"):
        model = FreeModel()
        try:
            design = model.prepare("L3")
            trained, validation = _forward_training(design["nominal"], design["defaults"])
        finally:
            model.close()
        metrics = _metrics(trained, count, validation)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        output = path.with_suffix(".tmp")
        with output.open("wb") as stream:
            np.savez_compressed(
                stream, **trained, training_rows=count, validation=json.dumps(metrics, allow_nan=False)
            )
        output.replace(path)
        _load.cache_clear()
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=65536)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    print(json.dumps(train(args.count, args.output), indent=2))
