"""C2 aperture height from open, unsteered, unpowered 4K camera exposures.

The six gate probabilities are tabulated offline for the nominal Titan. Only
central pixel counts and the published aperture specification enter this fit.
"""
from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from scipy.interpolate import CubicSpline


CUTS = ((8, 0), (8, 1), (8, 2), (7, 3), (7, 4), (6, 5))
TABLE = Path(__file__).resolve().parent / "models" / "pupil_reference.npz"


@lru_cache(maxsize=1)
def _responses(path):
    with np.load(path, allow_pickle=False) as table:
        z = table["z_mm"]
        low, fine = table["low"], table["fine"]
        z0, diameter = float(table["nominal_z_mm"]), float(table["diameter_um"])
        if (int(table["version"]) != 1 or not np.array_equal(table["cuts"], CUTS)
                or z0 != 656.94 or diameter != 70.
                or not np.array_equal(z, z0 + np.arange(-24, 25) * .25)
                or any(q.shape != (len(z), len(CUTS)) or not np.isfinite(q).all()
                       or np.any((q < 0) | (q > 1)) or np.any(np.diff(q[:, 0]) >= 0)
                       for q in (low, fine))):
            raise ValueError("Invalid pupil reference")
    return (z0, diameter, z, low, CubicSpline(z, low, extrapolate=False),
            CubicSpline(z, fine, extrapolate=False))


def _statistics(frames):
    a = np.asarray(frames)
    if (a.ndim != 3 or a.shape[1:] != (32, 32) or len(a) < 64 or a.dtype.kind not in "uif"
            or not np.isfinite(a).all() or a.min() < 0 or a.max() >= 4.e9
            or a[:, [0, -1]].any() or a[:, :, [0, -1]].any()):
        raise ValueError("Need at least 64 unclipped 32 by 32 pupil crops")
    dose = a.sum(axis=(1, 2), dtype=float)
    if np.min(dose) < 1.e7:
        raise ValueError("Insufficient pupil dose")
    # The gate edges coincide with pixel edges. Each gate includes the
    # corresponding sector under all sign changes and axis exchanges.
    y, x = np.abs(np.indices((32, 32)) - 15.5)
    gates = np.array([((x >= i) & (y >= j)) | ((y >= i) & (x >= j))
                      for i, j in CUTS], float).reshape(len(CUTS), -1)
    flat = a.reshape(len(a), -1)
    p = (flat @ gates.T) / dose[:, None]
    mean = p.mean(axis=0)
    active = np.flatnonzero(mean > 2.e-5)
    if len(active) < 3 or not 1.e-6 < mean[0] < .04:
        raise ValueError("Pupil boundary outside detector gates")
    # Nested gates are correlated. Account for both the million-ray cap
    # and the measured finite electron count of each open exposure.
    a = gates[active]
    weights = (flat / dose[:, None]).mean(axis=0)
    cov = ((a * weights) @ a.T - np.outer(mean[active], mean[active]))
    cov *= 1.e-6 + np.mean(1. / dose)
    if (not np.isfinite(cov).all() or np.linalg.cond(cov) > 1.e6
            or np.linalg.eigvalsh(cov)[0] <= 0.):
        raise ValueError("Degenerate aperture counts")
    return p, mean, active, cov


def _solve(frames, nominal):
    z0, diameter, grid, low, coarse_at, fine_at = _responses(TABLE)
    ap = nominal["c2_aperture"]
    if ap["z_mm"] != z0 or ap["diameter_um"] != diameter:
        raise ValueError("Unsupported public aperture")
    p, mean, active, cov = _statistics(frames)
    n = len(p)
    precision = np.linalg.inv(cov) * n
    # Starting at the best grid point keeps Gauss-Newton steps local even
    # at the ends of the mechanical tolerance range. Never extrapolate.
    residuals = (low - mean)[:, active]
    z = float(grid[np.argmin(np.sum((residuals @ precision) * residuals, axis=1))])
    log = []
    for _ in range(6):
        if not grid[0] <= z <= grid[-1]:
            raise ValueError("Aperture outside reference grid")
        pred, slope = coarse_at(z), coarse_at(z, 1)
        jac = slope[active]
        fisher = float(jac @ precision @ jac)
        if not np.isfinite(fisher) or fisher < 1.:
            raise ValueError("Weak aperture sensitivity")
        weights = (precision @ jac) / fisher
        step = float(weights @ (mean - pred)[active])
        log.append(dict(z_mm=z, step_um=step * 1000))
        if not np.isfinite(step) or abs(step) > .5:
            raise ValueError("Unsafe aperture increment")
        if abs(step) < .0001:
            break
        z += step
    else:
        raise ValueError("No stable aperture position")
    fine = fine_at(z)
    integ = float(weights @ (fine - pred)[active])
    if not np.isfinite(integ) or abs(integ) > .001:
        raise ValueError("Numerical aperture error too large")
    step = float(weights @ (mean - fine)[active])
    estimate = z + step
    final = fine + slope * step
    delta = (mean - final)[active]
    chi2 = float(delta @ precision @ delta) / (len(active) - 1)
    residual = (p - mean)[:, active] @ weights
    blocks = np.array([q.mean() for q in np.array_split(residual, max(2, n // 32))])
    se = 1. / np.sqrt(fisher)
    scatter = np.std(blocks, ddof=1) / np.sqrt(len(blocks))
    # Preserve the 1 micrometre model error floor of the direct fit.
    sigma = float(np.hypot(max(se * np.sqrt(max(1., chi2)), scatter), np.hypot(.001, integ)))
    if (not np.isfinite([estimate, sigma, chi2]).all() or chi2 > 6. or sigma > .035
            or not grid[0] <= estimate <= grid[-1]):
        raise ValueError("Open-pupil consistency check failed")
    return dict(usable=True, n=n, z_mm=float(estimate), se_um=sigma * 1000,
                formal_um=float(se * 1000), block_se_um=float(scatter * 1000),
                block_offsets_um=(blocks * 1000.).tolist(), quadrature_um=1000 * integ,
                chi2_reduced=chi2, mean=mean.tolist(), expected=final.tolist(),
                slope_per_mm=slope.tolist(), weights_mm=weights.tolist(),
                active=active.tolist(), history=log)


def solve(frames, nominal):
    """Return an explicit no-op when a reliable height cannot be inferred."""
    try:
        return _solve(frames, nominal)
    except (ValueError, ArithmeticError, KeyError, IndexError, TypeError,
            np.linalg.LinAlgError, OSError, BadZipFile, EOFError) as exc:
        return dict(usable=False, reason=str(exc), se_um=None, z_mm=None)
