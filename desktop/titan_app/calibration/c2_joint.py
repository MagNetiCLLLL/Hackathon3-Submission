"""Condition the nine condenser parameters on independent two-plane C2 wobbles."""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr, roots_legendre

from titan_app.calibration import c2_grating
from titan_app.calibration.c2_focus import STEER, command
from titan_app.calibration.calibration_current import _AXES
from titan_app.calibration.calibration_fit import check_stop
from titan_app.calibration.calibration_plan import C1, C2, DL, IL, P1, P2


@dataclass(frozen=True)
class Observation:
    mode: str
    cmd: object
    branch: int
    observed: float
    error: float


@lru_cache(maxsize=4)
def _nodes(n):
    t, w = roots_legendre(n)
    return (t + 1) / 2, w / 2


def split(a, b, sigma, spread, dx):
    """Predict the fraction on the right of the central vertical pixel boundary.

    A radial shell contributes acos(x/r)/pi on the far side of a cut at x.
    Integrate by parts to average this expression over the blurred beam.
    """
    if dx == 0.:
        return .5
    t, w = _nodes(128)
    r = np.abs(t * (a + b * t**2))
    sd = np.hypot(sigma, spread * t)
    limit = float(np.max(r + 8 * sd))
    if limit <= abs(dx):
        return float(dx > 0)
    x, weight = _nodes(96)
    angle = np.arccos(abs(dx) / limit)
    cut = (abs(dx) / np.cos(x * angle))[:, None]
    survival = ndtr((r - cut + sigma**2 / (2 * cut)) / np.maximum(sd, 1.e-14))
    tail = (weight @ (survival @ (2 * t * w))) * angle / np.pi
    return float(1 - tail if dx > 0. else tail)


def measure(mode, cmd, branch, a, o, shape, reference=None):
    """Reduce an open/sample pair or a subpixel split. Never use dose metadata."""
    n = int(a.sum())
    if (not n or a.max() >= np.iinfo(np.uint32).max or np.any(o <= 0)
            or np.any(o + a.shape >= shape)):
        return None
    if mode == "grating":
        if not reference:
            return None
        y = n / reference
        if not .20 < y < .60:
            return None
        err = np.sqrt(y * (1-y) / min(1.e6, reference) + y * (1+y) / reference)
    elif mode == "split":
        x = int(shape[1] // 2 - o[1])
        if not 0 < x < a.shape[1]:
            return None
        y = int(a[:, x:].sum()) / n
        if not .05 < abs(y-.5) < .495:
            return None
        err = np.sqrt(y * (1-y) * (1.e-6 + 1./n))
    else:
        raise ValueError("Expected a grating or detector split observation.")
    return Observation(mode, cmd, branch, float(y), float(err))


def predictions(model, params, rows, stop=None, *, exclude=None, errors=False):
    from titan_app.training.train_c2_bias import correction

    unit = model.predict(command(rows[0].cmd, shift=.1), params, 0)[0] / .1
    out, sd = [], []
    cache = {}
    for r in rows:
        check_stop(stop)
        floor = 0.
        if r.mode in ("split", "grating"):
            cmd = replace(r.cmd, deflectors=dict.fromkeys(r.cmd.deflectors, (0., 0.)))
            plane = model.plane[0][0] if r.mode == "split" else model.scope.sample.z
            key = (plane, cmd.lenses[C1], cmd.lenses[C2], r.branch)
            if key not in cache:
                cache[key] = c2_grating.radial(model, cmd, params, r.branch, plane, chromatic=True)
            geometry = cache[key]
            dx = unit * r.cmd.deflectors[STEER][0]
            val = split(*geometry, dx) if r.mode == "split" else c2_grating.transmission(*geometry)
            if dx < 0:
                # The mirrored cut is independent of the positive-drive training data.
                floor = .0005
            else:
                adjust, floor = correction(r.mode, cmd.lenses[C1], *geometry, dx, exclude=exclude)
                val += adjust
        else:
            from titan_app.calibration import c2_projection
            val = c2_projection.predict(model, r.cmd, params, r.branch)
        out.append(val)
        sd.append(np.hypot(r.error, floor))
    return (np.asarray(out), np.asarray(sd)) if errors else np.asarray(out)


def fit(model, params, upstream, rows, stop=None, *, exclude=None):
    """Work in whitened coordinates, including correlations inherited from the first fit."""
    from mlm3.column_oracle.score import prior_sigma
    if upstream["columns"] != [".".join(axis) for axis in _AXES]:
        raise ValueError("Unexpected covariance column order.")
    covariance = np.asarray(upstream["covariance_prior_units"])
    scales = np.array([prior_sigma(k, model.nominal[n]) for n, k in _AXES])
    transform = np.linalg.cholesky(covariance) * scales[:, None]
    axes = list(_AXES)
    lenses = {n for r in rows if r.mode == "projection" for n in (DL, IL, P1, P2) if r.cmd.lenses[n]}
    if len(lenses) > 1:
        raise ValueError("One projector is required per refinement block.")
    if lenses:
        lens = next(iter(lenses))
        axes.extend((lens, k) for k in ("z_mm", "gain", "half_width_mm", "hysteresis"))
        transform = np.pad(transform, ((0, 4), (0, 4)))
        transform[-4:, -4:] = np.diag([.09, .0005, .004, .00005])

    def unpack(x):
        out = {name: p.copy() for name, p in params.items()}
        for (name, k), d in zip(axes, transform @ x, strict=True):
            out[name][k] += float(d)
        return out

    y = np.array([r.observed for r in rows])
    initial, sigma = predictions(model, params, rows, stop, exclude=exclude, errors=True)
    x = np.zeros(len(axes))
    eye = np.eye(len(axes))

    def residual(x):
        return (predictions(model, unpack(x), rows, stop, exclude=exclude) - y) / sigma

    start = (initial - y) / sigma

    def jac(x):
        # Downstream gain and position do not enter either crossover image.
        matrix = np.zeros((len(rows), len(axes)))
        for i, h in enumerate(eye * .003):
            ids = [k for k, r in enumerate(rows) if i < 9 or r.mode == "projection"]
            selected = [rows[k] for k in ids]
            hi = predictions(model, unpack(x+h), selected, stop, exclude=exclude)
            lo = predictions(model, unpack(x-h), selected, stop, exclude=exclude)
            matrix[ids, i] = (hi-lo) / (.006 * sigma[ids])
        return matrix

    j = jac(x)
    for iteration in range(4):
        r = start if iteration == 0 else residual(x)
        offset = r - j @ x
        trial = least_squares(lambda v: np.r_[offset + j @ v, v], x, jac=lambda v: np.vstack([j, eye]),
                              loss="soft_l1", f_scale=2.5).x
        change = np.linalg.norm(trial-x)
        x = trial
        if change < .02:
            break
        if iteration == 0:
            j = jac(x)
    finish = residual(x)
    weight = 1. / np.hypot(1., finish / 2.5)
    cov = transform @ np.linalg.inv(eye + (j.T * weight) @ j) @ transform.T
    sd = np.sqrt(np.diag(cov))
    new = unpack(x)
    info = dict(initial_norm=float(np.linalg.norm(start)), final_norm=float(np.linalg.norm(finish)),
                correction_norm=float(np.linalg.norm(x)), iterations=iteration+1,
                initial_residuals=start.tolist(), final_residuals=finish.tolist(), errors=sigma.tolist(),
                observations=y.tolist(), predictions=(y + finish*sigma).tolist(),
                aperture_sd_um=float(sd[6]*1000), covariance=cov[:9,:9].tolist())
    if lenses:
        info["relay_nuisance"] = {name: new[lens][name] for _, name in axes[9:]}
        info["relay_adjustment_norm"] = float(np.linalg.norm(x[9:]))
    return new, sd[:9], info
