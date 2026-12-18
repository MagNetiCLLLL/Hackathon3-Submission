"""Estimate sample transmission near the C2-controlled illumination crossover.

Use on-axis rays of our independent, public-design model. All lengths
returned by radial and geometry are in micrometres. No images are acquired.
"""
from functools import lru_cache

import numpy as np
from scipy.special import ndtr, roots_legendre

from titan_app.calibration.calibration_plan import AP, C1, C2

_PERIOD = 0.463
_BAR = _PERIOD * 0.35


def _prefix(model):
    # The source-to-gun transfer is fixed for on-axis probes.
    z0 = 0.305
    src = model.scope.source
    matrix, _ = model.rs._paraxial_map(src.z, z0)
    state = np.array([1.0e-9 * matrix[:, 2], 1.0e-11 * matrix[:, 0]])
    return model.Rays(z0, state, np.zeros(2), np.ones(2), np.zeros((2, 2)))


def radial(model, cmd, params, branch, z, *, chromatic=False):
    """Return coefficients for |a*t + b*t**3| and Gaussian source sigma in micrometres.

    The distance z is in metres and t is normalized pupil radius. Set
    chromatic=True to also return the chromatic sigma coefficient at t=1.
    This is a centred reference. Steering, sample and HT bias are excluded.
    """
    if not np.isfinite(z) or z <= params.get(AP, model.nominal[AP])["z_mm"] * 1e-3:
        raise ValueError("The target plane must be downstream of C2 aperture.")
    if any(any(pair) for pair in cmd.deflectors.values()) or cmd.ht_volts:
        raise ValueError("Use an unsteered on-axis column at nominal HT.")
    if any(value for lens, value in cmd.lenses.items() if lens not in (C1, C2)):
        raise ValueError("Use only the first two condensers for crossover probes.")
    m = model
    m.apply(cmd, params, branch)
    if not hasattr(m, "_grating_prefix"):
        m._grating_prefix = _prefix(m)
    planes = [(m.elements[AP].z, "ap"), (z, "target")]
    path = m.rs.trace(m._grating_prefix, planes=planes, apertures=False, atol=(1e-23, 1e-21))
    # The two paraxial rays determine the slope accepted by the aperture
    # and the residual source magnification at fixed pupil position.
    A, B = [path.at(k)[0][:, :2] @ np.array([1.0, 1.0j]) for k in ("ap", "target")]
    source = m.scope.source
    source_sigma = source.virtual_source_size * 1e6 / 2.3548
    if not np.isfinite(abs(A[0])) or abs(A[0]) < 1.0e-17:
        raise ValueError("Ill-conditioned aperture transfer.")
    sigma = abs(B[1] - B[0] * A[1] / A[0]) * 1.0e11 * source_sigma
    angle = m.nominal[AP]["diameter_um"] * 0.5e-6 / (abs(A[0]) * 1.0e9)
    # Two pupil radii separate first-order transfer from cubic aberration.
    # Include the quadratic mean of the transfer over the energy window.
    E = source.energy_spread / 2.3548
    span = 20.0 + 3.0 * E
    states = np.zeros((6, 4))
    t = 1.0 / np.sqrt(2.0)
    states[:, 2] = np.tile([t, 1.0], 3) * angle
    rays = m.Rays(source.z, states, np.repeat([0.0, -span, span], 2), np.ones(6), np.zeros((6, 2)))
    q, alive = m.rs.trace(rays, planes=planes[1:], apertures=False).at("target")
    if not alive.all() or not np.isfinite(q).all():
        raise ValueError("Unusable ray in the crossover model.")
    centre, lo, hi = q[:, :2].reshape(3, 2, 2) * 1.0e6
    first, rim = (4 * centre + lo + hi) / 6
    linear = 2 * first / t - rim
    a = float(np.linalg.norm(linear))
    direction = linear / max(1e-12, a)
    b = float((rim - linear) @ direction)
    if chromatic:
        spread = abs((hi[1] - lo[1]) @ direction) * E / (2 * span)
        return a, b, float(sigma), float(spread)
    return a, b, float(sigma)


def geometry(model, cmd, params, branch):
    """Return edge radius, combined blur and signed cubic fraction."""
    a, b, sigma, spread = radial(model, cmd, params, branch, model.scope.sample.z, chromatic=True)
    return abs(a + b), float(np.hypot(sigma, spread)), b / max(abs(a + b), 1e-12)


@lru_cache(maxsize=8)
def _nodes(n):
    x, w = roots_legendre(n)
    return 0.5 * (x + 1), 0.5 * w


def transmission(a, b, sigma, spread, n=148, k=64):
    """Gaussian-broadened exposure through the central grating openings.

    For a ray of radius r, the angular fraction outside each bar changes
    at the straight edges and corners. Integrate its derivative against
    the radial survival function. Substituting u=sqrt(r**2-edge**2) removes
    the integrable square-root singularity at grazing incidence.
    """
    if not np.isfinite((a, b, sigma, spread)).all() or sigma < 0 or spread < 0:
        raise ValueError("Invalid radial transfer or negative blur.")
    t, w = _nodes(n)
    radius = abs(t * (a + b * t * t))
    sd = np.hypot(sigma, t * spread)
    bound = float(max(np.max(radius + 7 * sd), abs(a + b) + 7 * np.hypot(sigma, spread)))
    if not np.isfinite(bound) or max(np.max(radius + 4 * sd), abs(a + b) + 4 * np.hypot(sigma, spread)) > _PERIOD:
        raise ValueError("The illuminated disc extends beyond the central grating openings.")
    bound = min(bound, _PERIOD)
    if bound <= _BAR:
        return 0.25
    # For r < one period, the clear x intervals are [-period + bar, 0]
    # and [bar, period], with the same limits in y. Each boundary adds
    # or removes a circular segment, corrected for its corner overlap.
    x, q = _nodes(k)
    r_nodes, weights = [], []
    for d, lower, upper, factor in [
        (_BAR, 0.0, _PERIOD - _BAR, 1),
        (_BAR, _BAR, _PERIOD, 1),
        (_PERIOD - _BAR, _BAR, _PERIOD, -1),
        (_PERIOD - _BAR, 0.0, _PERIOD - _BAR, -1),
    ]:
        if bound <= np.hypot(d, lower):
            continue
        width = min(upper, np.sqrt(bound * bound - d * d)) - lower
        u = lower + width * x
        r = np.hypot(u, d)
        r_nodes.append(r)
        weights.append((factor * d * width / np.pi) * q / (r * r))
    r = np.concatenate(r_nodes)[:, None]
    if b == 0 and sigma == 0 and spread == 0:
        # For an ideal hard disc the survival function has a closed form.
        return float(0.25 + np.concatenate(weights) @ (1 - (r[:, 0] / a) ** 2))
    # First curvature correction for the transverse component of source blur.
    s = ndtr((radius - r + sigma * sigma / (2 * r)) / np.maximum(sd, 1e-12))
    return float(0.25 + np.concatenate(weights) @ (s @ (2 * t * w)))


def predict(model, cmd, params, branch):
    """Fraction of incident electrons transmitted by the calibration sample."""
    return transmission(*radial(model, cmd, params, branch, model.scope.sample.z, chromatic=True))
