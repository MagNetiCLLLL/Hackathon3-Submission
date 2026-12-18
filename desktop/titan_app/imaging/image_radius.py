"""On-axis aperture images for constraining L3 lens positions."""

from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize_scalar

from titan_app.calibration.calibration_measure import Sample
from titan_app.calibration.calibration_plan import AP, C2, C3, DL, IL, MINI, OL, OPTICS, P1, P2, Plan
from titan_app.imaging.image_condenser import _fractions, _rim

# Each pair is (lens excitation, C2 excitation). A C2-off reference
# constrains the lens strength. The other settings illuminate it from two
# distinct angles near a pupil crossover where translation changes the rim.
_PROBES = {
    C3: ((1.35, 0.0), (1.95, 1.65), (1.95, 1.97)),
    MINI: ((1.97, 0.0), (1.33, 1.73), (1.97, 1.97)),
    OL: ((0.112, 0.0), (0.285, 1.05), (0.285, 1.14)),
    DL: ((0.60, 0.0), (1.35, 0.91), (1.35, 0.995)),
    IL: ((0.62, 0.0), (1.42, 0.87), (1.42, 0.95)),
    P1: ((0.62, 0.0), (1.35, 0.85), (1.35, 0.94)),
    P2: ((1.23, 0.0), (1.95, 0.81), (1.95, 0.93)),
}


def radius_steps(defaults):
    """Collect identical centred pupils on both hysteresis branches."""
    p = Plan(defaults)
    for sign in (1, -1):
        for lens, pairs in _PROBES.items():
            for drive, cond in pairs:
                p.add("radius", lens, {lens: drive, C2: cond}, single=True, branch=sign)
    return [replace(s, commands=replace(s.commands, exposure_ms=1.0)) for s in p.steps]


def _lens(cmd):
    names = [n for n, u in cmd.lenses.items() if u and n != C2]
    if (
        len(names) != 1
        or names[0] not in OPTICS
        or cmd.specimen
        or cmd.ht_volts
        or any(any(pair) for pair in cmd.deflectors.values())
    ):
        raise ValueError("A pupil probe requires one lens downstream of C2 and no steering.")
    return names[0]


def radius_measure(cmd, branch, cropped_image, origin, shape):
    """Fit an on-axis rim and reject unresolved or detector-limited images."""
    lens = _lens(cmd)
    a = np.asarray(cropped_image)
    o, shape = np.asarray(origin), np.asarray(shape)
    if (
        branch not in (-1, 0, 1)
        or cmd.binning not in (1, 2, 4, 8, 16)
        or not np.isfinite(cmd.exposure_ms)
        or cmd.exposure_ms <= 0
        or a.ndim != 2
        or not np.issubdtype(a.dtype, np.integer)
        or np.any(a < 0)
        or o.shape != (2,)
        or shape.shape != (2,)
        or not np.isfinite(o).all()
        or not np.isfinite(shape).all()
    ):
        raise ValueError("Invalid pupil exposure or camera counts.")
    pitch = cmd.binning * 14.0
    center = shape / 2 - o
    if (
        not a.size
        or np.any(o <= 0)
        or np.any(o + a.shape >= shape)
        or np.any(center <= 0)
        or np.any(center >= a.shape)
        or a.sum() < 1000
        or int(a.max()) >= np.iinfo(np.uint32).max
        or max(a.shape) * pitch > 12000.0
    ):
        return None
    r, sd = _rim(a, pitch)
    if not np.isfinite(r + sd) or r < 1.8 * pitch:
        return None
    # This first estimate omits the field-dependent edge blur and is used
    # only for initialisation. Preserve pixels for the calibrated reduction.
    error = np.hypot(sd, 0.30 + 0.0018 * r)
    sample = Sample(
        "radius", lens, cmd, branch, np.array([0.0, 0.0, r]), np.array([1.0, 1.0, error]), np.zeros(2), 0.0
    )
    sample.radius_pixels = a
    sample.radius_center = center
    return sample


def _source_prefix(m, z0):
    """Only the accepted angle changes upstream of this field-free plane."""
    source = m.scope.source
    spread = 20.0 + 3.0 * source.energy_spread / 2.3548
    energies = np.array([0.0, -spread, spread])

    @lru_cache(maxsize=128)
    def bundle(angle):
        state = np.tile([0.0, 0.0, angle, 0.0], (3, 1))
        rays = m.Rays(source.z, state, energies, np.ones(3), np.zeros((3, 2)))
        end, _ = m.rs.trace(rays, planes=[(z0, "prefix")], apertures=False).at("prefix")
        return m.Rays(z0, end, energies, np.ones(3), np.zeros((3, 2)))

    return bundle


def _trace(model, cmd, params, branch):
    """Use rotational symmetry to trace two paraxial rays and three edge rays."""
    _lens(cmd)
    m = model
    m.apply(cmd, params, branch)
    source = m.scope.source
    if not hasattr(m, "_radius_ray"):
        # The source-to-gun transport is fixed for every on-axis probe.
        z0 = 0.305
        prefix, _ = m.rs._paraxial_map(source.z, z0)
        linear = np.stack([1.0e-9 * prefix[:, 2], 1.0e-11 * prefix[:, 0]])
        m._radius_ray = m.Rays(z0, linear, np.zeros(2), np.ones(2), np.zeros((2, 2)))
        m._radius_source = _source_prefix(m, z0)
    p = m.rs.trace(
        m._radius_ray, planes=[(m.elements[AP].z, "ap"), *m.plane], apertures=False, atol=(1.0e-23, 1.0e-21)
    )
    # Complex coefficients encode the rotation of a round magnetic lens.
    # The second ray propagates finite source size at fixed pupil coordinate.
    pa, pc = [p.at(key)[0][:, :2] @ np.array([1.0, 1.0j]) for key in ("ap", "camera")]
    a = abs(pa[0]) * 1.0e9
    b = abs(pc[0]) * 1.0e9
    pupil = m.nominal[AP]["diameter_um"] / 2
    if not np.isfinite(a + b) or a < 1.0e-8:
        raise ValueError("Degenerate paraxial aperture transfer.")
    angle = pupil * 1.0e-6 / a
    energy_sd = source.energy_spread / 2.3548
    spread = 20.0 + 3 * energy_sd
    rays = m._radius_source(angle)
    end, alive = m.rs.trace(rays, planes=m.plane, apertures=False).at("camera")
    if not alive.all() or not np.isfinite(end).all():
        raise ValueError("Non-finite rim in the independent optical model.")
    xy = end[:, :2] * 1.0e6
    # Match the mean of a quadratic energy transfer over the interval
    # retained by a linear-in-energy camera map.
    mean = (4.0 * xy[0] + xy[1] + xy[2]) / 6.0
    r = np.linalg.norm(mean)
    chromatic = abs((xy[2] - xy[1]) @ mean) * energy_sd / (2 * spread * max(r, 1.0e-6))
    source_mag = abs(pc[1] - pc[0] * pa[1] / pa[0]) * 1.0e11
    blur = np.hypot(chromatic, source_mag * source.virtual_source_size * 1.0e6 / 2.3548)
    r0 = np.linalg.norm(xy[0])
    cubic = (r0 - pupil * b / a) / max(r0, 1.0e-6)
    return r, blur, cubic


def radius_predict(model, cmd, params, branch):
    """Return the geometric rim radius in micrometres."""
    r, _, _ = _trace(model, cmd, params, branch)
    return np.array([0.0, 0.0, r])


def _edge_fit(sample, pitch, blur, cubic):
    """Conditional Poisson fit on the rim, including unoccupied outer bins.

    Rarely occupied edge pixels bias a square-root loss toward smaller radii.
    Fold the four equivalent quadrants and condition on the total count in
    the edge region to eliminate the unknown brightness of each exposure.
    """
    a = sample.radius_pixels
    r0, sd = _rim(a, pitch, blur, cubic)
    if not np.isfinite(r0 + sd):
        return r0, np.inf
    cy, cx = sample.radius_center
    iy, ix = np.nonzero(a)
    ix_fold = np.abs(ix + 0.5 - cx).astype(int)
    iy_fold = np.abs(iy + 0.5 - cy).astype(int)
    size = max(int(np.ceil((r0 + 5 * blur) / pitch)) + 2, 1 + int(max(ix_fold.max(), iy_fold.max())))
    counts = np.zeros((size, size))
    np.add.at(counts, (iy_fold, ix_fold), a[iy, ix])
    x, y = np.indices(counts.shape)
    edge = np.hypot(x + 1, y + 1) * pitch > r0 - 5 * blur - 0.65 * pitch
    x, y, k = x[edge], y[edge], counts[edge]
    if k.sum() == 0:
        return r0, np.inf
    k /= k.sum()
    t = np.arange(-4.0, 4.01, 0.4)[:, None]
    w = np.exp(-0.5 * t[:, 0] ** 2)
    shifts = t * max(0.08, blur)

    def loss(r):
        u = (r + shifts) / pitch
        area = (w / u[:, 0] ** 2) @ _fractions(x, y, u, cubic)
        return -k @ np.log(np.maximum(1.0e-20, area / max(area.sum(), 1.0e-16)))

    width = min(0.4 * r0, max(6.0 * sd, 0.45 * pitch))
    fit = minimize_scalar(loss, bounds=(r0 - width, r0 + width), method="bounded", options={"xatol": 1.0e-5})
    if not fit.success or abs(fit.x - r0) > 0.98 * width:
        return r0, np.hypot(sd, width)
    return float(fit.x), sd


def refine_radius(model, sample, params):
    """Re-fit pixels in place after the first pass has resolved hysteresis."""
    r, blur, cubic = _trace(model, sample.cmd, params, sample.branch)
    pitch = 14.0 * sample.cmd.binning
    if r < pitch * 1.6 or abs(cubic) > 0.09 or blur > 0.075 * r:
        sample.sigma[2] = max(sample.sigma[2], 0.1 * sample.y[2], 12.0)
        return
    radius, sd = _edge_fit(sample, pitch, blur, cubic)
    if not np.isfinite(radius + sd):
        sample.sigma[2] = max(sample.sigma[2], 12.0)
        return
    # Retain floors for polynomial camera maps and the shared uncertainty
    # of the C2 and aperture calibration. Very broad rims have sparse tails.
    error = np.hypot(sd, 0.035 + 0.00013 * radius)
    if sample.cmd.lenses[C2]:
        error = np.hypot(error, 0.075 + 0.00015 * radius)
    sample.y[2] = radius
    sample.sigma[2] = error
