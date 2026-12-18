"""Design and read four magnified C2 aperture images without a camera connection."""

from dataclasses import replace

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

from titan_app.calibration.calibration_fit import check_stop
from titan_app.calibration.calibration_plan import AP, C2, DL, IL, P1, P2, Plan
from titan_app.imaging.image_radius import _lens, _trace


_RELAYS = (DL, IL, P1, P2)
_HALF_WIDTH = 2048 * 14.0  # Detector half-width in micrometres, independent of binning.


def _step(defaults, lens, drive, c2, branch):
    series = Plan(defaults)
    series.add("c2_refine", "projection", {C2: c2, lens: drive}, single=True, branch=branch)
    step = series.steps[0]
    return replace(step, commands=replace(step.commands, exposure_ms=2.0, binning=2))


def _usable(r, blur, cubic):
    return (
        np.isfinite([r, blur, cubic]).all() and 1400.0 <= r <= 0.85 * _HALF_WIDTH
        and 0.0 <= blur < 0.015 * r and abs(cubic) < 0.045 and r + 6 * blur < _HALF_WIDTH
    )


def _features(c2, drive):
    # A tensor of cubic polynomials, scaled to keep the regression well conditioned.
    x, y = np.broadcast_arrays((c2 - 1.54) / 0.45, (drive - 1.45) / 0.55)
    return np.polynomial.chebyshev.chebvander2d(x, y, [3, 3])


def _propose(model, defaults, params, lens, stop):
    """Fit a local response surface to the public model, then search a denser grid."""
    train, outputs = [], []
    for u in np.linspace(1.15, 1.99, 6):
        for v in np.linspace(0.92, 1.99, 5):
            check_stop(stop)
            cmd = _step(defaults, lens, float(v), float(u), 0).commands
            try:
                r, blur, cubic = _trace(model, cmd, params, 0)
            except ValueError:
                continue
            if np.isfinite([r, blur, cubic]).all() and r > 500 and abs(cubic) < 0.08:
                train.append((u, v))
                outputs.append((r, blur, cubic))
    if len(train) < 16:
        return [], 0
    matrix = _features(*np.array(train).T)
    coef, _, rank, _ = np.linalg.lstsq(matrix, outputs, rcond=1e-9)
    if rank < 16:
        return [], 0
    # Match the relay drive across two well separated C2 settings so their
    # relative response is much less sensitive to the relay magnification.
    u, v = np.meshgrid(np.linspace(1.53, 1.99, 47), np.linspace(0.92, 1.99, 55))
    u, v = u.ravel(), v.ravel()
    low = np.maximum(1.15, u - 0.40)
    r, blur, cubic = (_features(u, v) @ coef).T
    a, b, c = (_features(low, v) @ coef).T
    valid = (
        (r > 0.20 * _HALF_WIDTH) & (r < 0.83 * _HALF_WIDTH)
        & (a > 1700) & (a < 0.8 * r)
        & (np.abs(cubic) < 0.043) & (np.abs(c) < 0.043)
        & (blur < 0.014 * r) & (b < 0.014 * a)
    )
    # Prefer large, well sampled pupils and small d log(radius)/d log(drive).
    slope = ((_features(u, 1.001 * v) - _features(u, 0.999 * v)) @ coef[:, 0]) / 0.002
    quality = np.where(valid, r / np.hypot(1, slope / np.maximum(r, 1)), -np.inf)
    candidates = []
    for i in np.argsort(-quality):
        if not valid[i] or len(candidates) >= 3:
            break
        if all(abs(v[i] - d) > 0.15 or abs(u[i] - h) > 0.10 for d, _, h in candidates):
            candidates.append(tuple(round(float(t), 5) for t in (v[i], low[i], u[i])))
    return candidates, len(r)


def _floor(r):
    # Weak constraint: allow for camera map truncation and an imperfect edge profile.
    return 0.15 + 0.00016 * r


def _rank(model, params, lens, steps, stop):
    def trace(state):
        values = []
        for s in steps:
            check_stop(stop)
            values.append(_trace(model, s.commands, state, s.branch))
        return np.asarray(values)

    def response(name, field, step):
        element = params.get(name, model.nominal[name])

        def shifted(delta):
            return params | {name: element | {field: element[field] + delta}}

        return 0.5 * (trace(shifted(step))[:, 0] - trace(shifted(-step))[:, 0])

    base = trace(params)
    if not all(_usable(*row) for row in base):
        return None
    r = base[:, 0]
    # The score measures a 10 um aperture shift relative to model uncertainty
    # and plausible shared nuisance changes in the projection lens and C2.
    signal = response(AP, "z_mm", 0.010)
    nuisance = np.column_stack([
        response(lens, "gain", 1e-4), response(lens, "z_mm", 0.030),
        response(C2, "gain", 1e-4), response(C2, "z_mm", 0.020),
    ])
    if not np.isfinite(nuisance).all() or not np.isfinite(signal).all():
        return None
    cov = np.diag(_floor(r) ** 2) + nuisance @ nuisance.T
    score = float(signal @ np.linalg.solve(cov, signal))
    if not np.isfinite(score) or score < 1e-4:
        return None
    return dict(score=score, predicted_radius_um=r.tolist(), fill=(r / _HALF_WIDTH).tolist(),
                shift_per_10um=signal.tolist(), blur_um=base[:, 1].tolist(), cubic=base[:, 2].tolist())


def plan(model, defaults, params, stop=None):
    """Return one matched four-frame packet and its public-model design diagnostics."""
    records = []
    screened = 0
    for lens in _RELAYS:
        candidates, n = _propose(model, defaults, params, lens, stop)
        screened += n
        for drive, low, high in candidates:
            steps = [_step(defaults, lens, drive, c2, branch) for branch in (1, -1) for c2 in (low, high)]
            try:
                info = _rank(model, params, lens, steps, stop)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if info:
                info.update(lens=lens, drive=drive, c2=[low, high])
                records.append((steps, info))
    if not records:
        return [], dict(lens=None, screened=screened, reason="No reliable projected pupil pair.")
    # A smaller image is usable for columns that cannot fill the desired field.
    steps, report = max(records, key=lambda pair: (min(pair[1]["fill"][1::2]) >= 0.60, pair[1]["score"]))
    report.update(screened=screened, verified=len(records))
    return steps, report


def _validate(cmd, branch):
    if (_lens(cmd) not in _RELAYS or not 0 < cmd.lenses[C2] < 2 or branch not in (-1, 1)
            or cmd.binning not in (1, 2, 4) or not 1 <= cmd.exposure_ms <= 10):
        raise ValueError("Invalid C2 projection settings.")


def predict(model, cmd, params, branch):
    """Predict the physical rim radius in micrometres for a fixed command."""
    _validate(cmd, branch)
    return float(_trace(model, cmd, params, branch)[0])


def _profile(a, origin, side):
    """Count electrons by radius on the calibrated detector axis, including empty bins."""
    # Eighth-pixel bins. The crop need not be symmetric. Use all four
    # quadrants of the full detector for the area of each annulus.
    q = np.arange(side // 2) + 0.5
    radial = (8 * np.hypot(q[:, None], q)).astype(np.int32)
    area = 4 * np.bincount(radial.ravel())
    rows, cols = np.nonzero(a)
    y, x = (np.abs(i + o + 0.5 - side / 2).astype(int) for i, o in zip((rows, cols), origin))
    idx = radial[y, x]
    counts = np.bincount(idx, weights=a[rows, cols], minlength=len(area))
    r = (np.arange(len(area)) + 0.5) / 8
    return r, counts, area, idx


def _fit(a, origin, side, pitch, blur, cubic):
    r, counts, area, idx = _profile(a, origin, side)
    total = counts.sum()
    # Initialize from observed counts, independently of the predicted radius.
    # A cubic distortion maps fractional pupil radius u to u + c*(u^3-u).
    r0 = r[np.searchsorted(np.cumsum(counts), 0.95 * total)] / (np.sqrt(0.95) * (1 - 0.05 * cubic))
    width = np.hypot(blur / pitch, 1 / np.sqrt(12))
    if r0 < 24 or r0 + 6 * width >= side / 2:
        return None
    inner = r < 0.8 * r0
    # Interior occupancy distinguishes sparse ray packets from a high-dose
    # image. Extra electrons per packet cannot compensate for few rays.
    fraction = np.count_nonzero(inner[idx]) / area[inner].sum()
    effective = min(total, 1_000_000)
    if fraction < 0.98:
        effective = min(effective, -np.log1p(-fraction) * np.pi * r0**2)
    if effective < 4000:
        return None
    edge = (np.abs(r - r0) < 7 * width) & (area > 0)
    u = r[edge]
    k = counts[edge] * (effective / total)
    if k.sum() < 100:
        return None

    def loss(radius):
        # Conditional radial likelihood. The Gaussian line spread combines
        # chromatic/source blur with the variance of a square camera pixel.
        p = area[edge] * (1 + 2 * cubic - 4 * cubic * (u / radius)**2) * ndtr((radius - u) / width)
        return -k @ np.log(np.maximum(1e-30, p / p.sum()))

    fit = minimize_scalar(loss, bounds=(r0 - 4 * width, r0 + 4 * width), method="bounded")
    if not fit.success or abs(fit.x - r0) > 3.9 * width:
        return None
    h = 0.01 * width
    curvature = (loss(fit.x - h) + loss(fit.x + h) - 2 * fit.fun) / h**2
    if not np.isfinite(curvature) or curvature <= 0:
        return None
    radius = fit.x * pitch
    sigma = np.hypot(pitch / np.sqrt(curvature), _floor(radius))
    return float(radius), float(sigma)


def measure(model, cmd, params, branch, a, o, shape):
    """Fit a projected on-axis aperture. Return (radius, sigma) in um or None."""
    _validate(cmd, branch)
    a, o, shape = map(np.asarray, (a, o, shape))
    if (a.ndim != 2 or a.dtype != np.uint32 or o.shape != (2,) or shape.shape != (2,)
            or not np.issubdtype(o.dtype, np.integer) or np.any(shape != 4096 // cmd.binning)):
        raise ValueError("Invalid camera geometry or pixel counts.")
    if (not a.size or np.any(o <= 0) or np.any(o + a.shape >= shape)
            or np.any(o >= shape // 2) or np.any(o + a.shape <= shape // 2)
            or int(a.max()) == np.iinfo(np.uint32).max or a.sum() < 4000):
        return None
    try:
        r, blur, cubic = _trace(model, cmd, params, branch)
    except ValueError:
        return None
    if not _usable(r, blur, cubic):
        return None
    return _fit(a, o, int(shape[0]), 14.0 * cmd.binning, blur, cubic)
