"""Image-only calibration of the L3 condenser pair and C2 aperture.

Each exposure provides two independent measurements. The total number of
counts constrains the solid angle accepted by the pupil. Its rim fixes the
absolute length scale. Neither channel needs the incident-dose readback.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares, lsq_linear

from .calibration_current import _AXES, _pack
from .calibration_optics import Optics
from .calibration_plan import AP, C1, C2
from .l1_measure import effective_count
from .l3_practice import practice_prior
from .column_types import Commands


@dataclass(frozen=True)
class Pupil:
    cmd: Commands
    branch: int
    counts: int
    radius_um: float
    sd_um: float
    pixels: np.ndarray | None = field(default=None, compare=False, repr=False)


def _fractions(x, y, radius, cubic=0.0):
    """Exact circle/pixel intersections for pixels in the first quadrant."""
    r2 = radius**2
    lo = np.clip(np.sqrt(np.maximum(r2 - (y + 1) ** 2, 0.0)), x, x + 1)
    hi = np.clip(np.sqrt(np.maximum(r2 - y * y, 0.0)), x, x + 1)

    def area(t):
        u = np.minimum(t / radius, 1.0)
        return 0.5 * r2 * (np.arcsin(u) + u * np.sqrt(1.0 - u * u))

    flat = np.clip(lo - x + area(hi) - area(lo) - y * (hi - lo), 0.0, 1.0)
    if cubic == 0.0:
        return flat

    def second(t):
        theta = np.arcsin(np.minimum(t / radius, 1.0))
        return r2 * r2 * (theta / 4 + np.sin(2 * theta) / 12 - np.sin(4 * theta) / 48)

    # An off-axis pupil ray at fraction u reaches radius a*u + b*u^3.
    # Integrate the leading radial density variation over the pixel.
    full = (lo**3 - x**3) / 3 + (lo - x) * (y * y + y + 1 / 3)
    partial = second(hi) - second(lo) - y * (hi**3 - lo**3) / 3 - (hi - lo) * y**3 / 3
    return np.maximum(0.0, (1 + 2 * cubic) * flat - 4 * cubic * (full + partial) / r2)


def _rim(image, pitch, blur=None, cubic=0.0, *, expected_radius=None):
    """Fit the rim in camera coordinates, allowing for partially occupied pixels.

    A centred open beam lies on an integer pixel boundary along both axes.
    A sparse edge may therefore create an odd-sized crop. Infer the boundary
    from the first moment instead of assuming the crop centre.
    """
    count = float(image.sum())
    axes, var = [], 0.0
    for axis in (0, 1):
        p = image.sum(axis=axis, dtype=float) / count
        pos = np.arange(len(p)) + 0.5
        origin = round(p @ pos)
        var += p @ ((pos - origin) ** 2)
        axes.append(np.abs(pos - origin) - 0.5)
    approx = np.sqrt(max(2.0 * (var - 1 / 6), 0.05))
    # A known relay magnification can locate the fitting annulus more
    # accurately than the second moment of a strongly aberrated pupil.
    if expected_radius is not None:
        approx = expected_radius / pitch
    if approx <= 1.1:
        # A subpixel disk cannot be localized reliably. Its integrated
        # intensity is still useful if the original detector was not clipped.
        return approx * pitch, np.inf
    x, y = np.meshgrid(*axes)
    n_eff = effective_count(image, (x + 0.5)**2 + (y + 0.5)**2 < (0.72 * approx)**2)
    # Surround the observed crop by a ring of zero counts.
    x = np.pad(x, 1, mode="edge")
    y = np.pad(y, 1, mode="edge")
    x[:, [0, -1]] += 1
    y[[0, -1], :] += 1
    pixel = np.pad(image.astype(float), 1)
    zone = (np.hypot(x, y) < approx + 1.2) & (np.hypot(x + 1, y + 1) > approx - 1.25)
    x, y, pixel = x[zone], y[zone], pixel[zone]
    # Estimate the radius from the *relative* edge profile to marginalize
    # changes of the brightness from weak radial aberrations.
    total = float(pixel.sum())
    k = total / count * n_eff
    root = np.sqrt(k * pixel / total)
    # The 0.8 eV source energy distribution blurs the apparent pupil rim.
    # Fit the radius marginalized over that chromatic distribution.
    t = np.arange(-4.0, 4.01, 0.4)[:, None]
    shifts = t * max(0.05 / pitch, approx * 0.0054 if blur is None else blur / pitch)
    weights = np.exp(-0.5 * t[:, 0] ** 2)
    weights /= weights.sum()

    def residual(v):
        areas = (weights / (v[0] + shifts[:, 0]) ** 2) @ _fractions(x, y, v[0] + shifts, cubic)
        return 2.0 * (np.sqrt(k * areas / max(areas.sum(), 1.0e-12)) - root)

    fit = least_squares(
        residual, [approx], bounds=(max(0.5, approx - 1.0), approx + 1.0), xtol=1.0e-8, ftol=1.0e-8
    )
    sd = pitch / max(np.linalg.norm(fit.jac), 1.0e-9)
    sd *= max(1.0, np.linalg.norm(fit.fun) / np.sqrt(max(1, np.count_nonzero(pixel) - 1)))
    return float(fit.x[0] * pitch), float(sd)


def measure_image(cmd, branch, cropped_image):
    """Reduce one verified, unclipped open-beam image with all steering off."""
    a = np.asarray(cropped_image)
    if (
        cmd.specimen
        or cmd.ht_volts
        or any(any(pair) for pair in cmd.deflectors.values())
        or any(v for n, v in cmd.lenses.items() if n not in (C1, C2))
    ):
        raise ValueError("Pupil measurements require only C1 and C2 enabled.")
    if (
        branch not in (-1, 0, 1)
        or cmd.binning not in (1, 2, 4, 8, 16)
        or cmd.exposure_ms <= 0
        or not np.isfinite(cmd.exposure_ms)
        or a.ndim != 2
        or not np.issubdtype(a.dtype, np.integer)
        or not a.size
        or np.any(a < 0)
        or int(a.max()) >= np.iinfo(np.uint32).max
        or not np.any(a)
    ):
        raise ValueError("Invalid pupil exposure or camera counts.")
    radius, sd = _rim(a, 14.0 * cmd.binning)
    return Pupil(cmd, branch, int(a.sum()), radius, sd, a)


class _ImageFit:
    def __init__(self, nominal, singles, progress, stop):
        self.progress, self.stop = progress, stop
        self.check()
        if not singles:
            raise ValueError("Missing condenser images.")
        ref, *sweep = singles
        up, down = [[r for r in sweep if r.branch == sign] for sign in (1, -1)]
        if (
            ref.branch
            or any(ref.cmd.lenses.values())
            or not up
            or len(sweep) != len(up) * 2
            or any(a.cmd != b.cmd for a, b in zip(up, down, strict=True))
        ):
            raise ValueError("Require an all-off image followed by matched condenser sweeps.")
        self.rows, self.n = [ref, *up, *down], len(up)
        self.model = Optics(nominal)
        from .public_design import prior_sigma

        self.center = np.array([nominal[n].get(k, 0.0) if k != "hysteresis" else 0.0 for n, k in _AXES])
        self.scale = np.array([prior_sigma(k, nominal[n]) for n, k in _AXES])
        self.model.rs.rtol = 1.0e-9
        self.model.apply(ref.cmd, {}, 0)
        self.z0 = min(
            0.305,
            0.001 * (self.center[0] - 2.5 * self.scale[0] - 20 * (self.center[1] + 2.5 * self.scale[1])),
        )
        source = self.model.scope.source.z
        prefix, _ = self.model.rs._paraxial_map(source, self.z0)
        self.ray = self.model.Rays(
            self.z0, 1.0e-9 * prefix[:, 2][None, :], np.zeros(1), np.ones(1), np.zeros((1, 2))
        )
        self.pupil = nominal[AP]["diameter_um"] * 0.5
        self.counts = np.array([r.counts for r in self.rows], dtype=float)
        if not np.all(np.isfinite(self.counts) & (self.counts > 0)):
            raise ValueError("Non-positive or invalid integrated count.")
        self.obs = np.log(self.counts / np.array([r.cmd.exposure_ms for r in self.rows]))
        self.radii = np.array([r.radius_um for r in self.rows])
        self.sd = np.hypot([r.sd_um for r in self.rows], 0.03)
        self.usable = np.isfinite(self.sd) & (self.radii > 47.0)
        self.iterations = {}

    def check(self):
        if self.stop is not None and self.stop.is_set():
            raise InterruptedError("Condenser image calibration stopped.")

    def params(self, x):
        return _pack(self.center + x * self.scale)

    def predict(self, x, ids, exact=False, correct=False):
        """Axisymmetry gives |det B| from the squared radial response of one ray."""
        self.check()
        params = self.params(x)
        m = self.model
        values = np.empty((2, len(ids)))
        for i, j in enumerate(ids):
            r = self.rows[j]
            m.apply(r.cmd, params, r.branch)
            path = m.rs.trace(
                self.ray,
                planes=[(m.elements[AP].z, "ap"), *m.plane],
                apertures=False,
                atol=(1.0e-23, 1.0e-21),
            )
            a = np.linalg.norm(path.at("ap")[0][0, :2]) * 1.0e9
            b = np.linalg.norm(path.at("camera")[0][0, :2]) * 1.0e9
            values[:, i] = (-2 * np.log(a), self.pupil * b / a)
            if exact and self.usable[j]:
                state = np.tile([0.0, 0.0, self.pupil * 1.0e-6 / a, 0.0], (3, 1))
                dE = 20.0 + 3.0 * m.scope.source.energy_spread / 2.3548
                rim = m.Rays(m.scope.source.z, state, np.array([0.0, -dE, dE]), np.ones(3), np.zeros((3, 2)))
                end, _ = m.rs.trace(rim, planes=m.plane, apertures=False).at("camera")
                # Average against a uniform interval for the source transfer
                # curve. The linear fit in energy retains its mean curvature.
                xy = (4.0 * end[0, :2] + end[1, :2] + end[2, :2]) / 6.0
                values[1, i] = np.linalg.norm(xy) * 1.0e6
                if correct and r.pixels is not None:
                    rd = np.linalg.norm(end[:, :2], axis=1) * 1.0e6
                    blur = abs(rd[2] - rd[1]) / (2 * dE) * m.scope.source.energy_spread / 2.3548
                    cubic = (rd[0] - self.pupil * b / a) / max(rd[0], 1.0e-6)
                    radius, sd = _rim(r.pixels, r.cmd.binning * 14.0, blur, np.clip(cubic, -0.05, 0.05))
                    self.radii[j] = radius
                    self.sd[j] = np.hypot(sd, 0.025)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite aperture transfer in the image-only model.")
        return values

    def refine(self, x, stage):
        n = self.n
        static, hyst = stage == "static", stage == "hysteresis"
        active = np.arange(7) if static else np.arange(7, 9) if hyst else np.arange(9)
        ids = np.arange(1 + n if static else len(self.rows))
        target = self.obs
        if static:
            target = np.r_[target[0], 0.5 * (target[1 : n + 1] + target[n + 1 :])]
            weights = np.full(len(ids), 1000.0)
        else:
            weights = np.sqrt(self.counts)

        def transform(values):
            if hyst:
                return (values[1 : n + 1] - values[n + 1 :]) / np.sqrt(
                    1 / self.counts[1 : n + 1] + 1 / self.counts[n + 1 :]
                )
            return weights * (values - np.average(values, weights=weights**2))

        def stack(values):
            out = transform(values[0])
            if stage == "rim":
                out = np.r_[out, (values[1] / self.sd)[self.usable]]
            return out

        low = np.where(active >= 7, 0.0, -2.5)
        v = x[active].copy()
        self.iterations[stage] = 0

        def full(z):
            out = x.copy()
            out[active] = z
            return out

        def residual(z):
            values = self.predict(full(z), ids, exact=stage == "rim")
            values[0] -= target
            if stage == "rim":
                values[1] -= self.radii
            return np.r_[stack(values), z]

        def jac(z):
            u = full(z)
            base = self.predict(u, ids)
            cols = []
            for j in active:
                name, _ = _AXES[j]
                relevant = np.array(
                    [i for i in ids if name == AP or self.rows[i].cmd.lenses[name]], dtype=int
                )
                dx = np.zeros(9)
                dx[j] = 0.0002
                column = np.zeros_like(base)
                column[:, relevant] = (self.predict(u + dx, relevant) - base[:, relevant]) / dx[j]
                cols.append(stack(column))
            it = self.iterations[stage] = self.iterations[stage] + 1
            if self.progress:
                self.progress(it, it + 1, f"L3 / pupil images / {stage} / iteration {it}")
            return np.vstack([np.array(cols).T, np.eye(len(z))])

        best, cost = v.copy(), np.inf
        for _ in range(10):
            r = residual(v)
            if np.linalg.norm(r) < cost:
                best, cost = v.copy(), np.linalg.norm(r)
            a = jac(v)
            step = lsq_linear(a, -r, bounds=(low - v, 2.5 - v), method="bvls").x
            if np.linalg.norm(step) < 2.0e-4 and np.linalg.norm(a @ step) < 0.05:
                break
            v = np.clip(v + step / max(1.0, max(abs(step)) / 1.3), low, 2.5)
        else:
            fit = least_squares(residual, best, jac=jac, bounds=(low, 2.5), max_nfev=80, xtol=1.0e-5)
            if not fit.success:
                raise RuntimeError(f"Condenser image fit failed. {fit.message}")
            v, r, a = fit.x, fit.fun, fit.jac
        return full(v), r[: -len(v)], a[: -len(v)]


def solve_images(nominal, singles, progress=None, stop=None):
    """Fit the nine upstream parameters using raw pixel counts and open-beam radii."""
    problem = _ImageFit(nominal, singles, progress, stop)
    x = np.zeros(9)
    x, _, _ = problem.refine(x, "static")
    x[7:] = practice_prior().mean / problem.scale[7:]
    x, _, _ = problem.refine(x, "hysteresis")
    x, _, _ = problem.refine(x, "flux")
    problem.predict(x, np.arange(len(problem.rows)), exact=True, correct=True)
    x, residual, matrix = problem.refine(x, "rim")
    reduced = float(residual @ residual / max(1, len(residual) - 10))
    cov = np.linalg.inv(np.eye(9) + matrix.T @ matrix / max(1.0, reduced))
    sd = np.sqrt(np.diag(cov)) * problem.scale
    predicted = problem.predict(x, np.arange(len(problem.rows)), exact=True)
    comparisons = [
        {
            "index": i,
            "c1": r.cmd.lenses[C1],
            "c2": r.cmd.lenses[C2],
            "branch": r.branch,
            "measured_log_ratio": float(problem.obs[i] - problem.obs[0]),
            "predicted_log_ratio": float(predicted[0, i] - predicted[0, 0]),
            "rim_um": float(problem.radii[i]) if problem.usable[i] else None,
            "predicted_rim_um": float(predicted[1, i]) if problem.usable[i] else None,
            "rim_sigma_um": float(problem.sd[i]) if problem.usable[i] else None,
        }
        for i, r in enumerate(problem.rows)
    ]
    diag = {
        "comparisons": comparisons,
        "iterations": problem.iterations,
        "samples": len(problem.rows),
        "predictions": problem.model.calls,
        "columns": [".".join(a) for a in _AXES],
        "covariance_prior_units": cov.tolist(),
        "reduced_chi2": reduced,
        "residuals": residual.tolist(),
        "source": "camera counts and fitted rim",
    }
    return problem.params(x), _pack(sd), diag
