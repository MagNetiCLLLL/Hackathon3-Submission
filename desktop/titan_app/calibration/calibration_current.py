"""Estimate the L3 condensers and C2 aperture from beam-current ratios and spot radii.

Use the same machine's all-off reference. Its source intensity need not be
the same as that of an L2 run or a nominal free-control simulation.
"""

import numpy as np
from scipy.constants import elementary_charge
from scipy.optimize import least_squares, lsq_linear

from titan_app.calibration.calibration_optics import Optics
from titan_app.calibration.calibration_plan import AP, C1, C2


# Stay away from the first C1 crossover and avoid approaching the upper
# command limit on a downward sweep. Mixed settings probe the C1-C2 spacing.
_C1_SCAN = (.17, .69, .87, 1.05, 1.24)
_C2_SCAN = (.48, .82, 1.12, 1.34, 1.55)
_MIXED = tuple((a, b) for a in (.73, .98, 1.22) for b in (.54, 1.00, 1.45))

# Engineering allowances for finite pupil quadrature and the pixel-disc model.
# These systematic terms can affect many exposures in the same direction.
_RADIUS_SCALE_SD = np.hypot(.001, .001)


def add_currents(p):
    """Append one open-column reference and 19 matched pairs of approach directions."""
    p.add(AP, "current", single=True, branch=0)
    for direction in (1, -1):
        for value in _C1_SCAN:
            p.add(C1, "current", {C1: value}, single=True, branch=direction)
        for value in _C2_SCAN:
            p.add(C2, "current", {C2: value}, single=True, branch=direction)
        for a, b in _MIXED:
            p.add(AP, "current", {C1: a, C2: b}, single=True, branch=direction)


_AXES = tuple((name, k) for name in (C1, C2) for k in ("z_mm", "half_width_mm", "gain")) + (
    (AP, "z_mm"), (C1, "hysteresis"), (C2, "hysteresis"))


def _pack(values):
    params = {C1: {}, C2: {}, AP: {}}
    for (name, key), value in zip(_AXES, values, strict=True):
        params[name][key] = float(value)
    return params


def _pixel_radius(radius, binning):
    """Apply the camera's second-moment estimator to a centred uniform disc."""
    pitch = 14. * binning
    # With the beam centred between four pixels, integrate the circular
    # marginal over positive pixel bins and reflect about the optic axis.
    edges = np.arange(1., 1. + max(1, int(np.ceil(radius / pitch))))
    u = np.minimum(edges * pitch / max(1.e-9, radius), 1.)
    half = (np.arcsin(u) + u*np.sqrt(1.-u*u)) * (2./np.pi)
    variance = np.diff(np.r_[0., half]) @ (edges - .5)**2
    return pitch * np.sqrt(max(0., 4.*variance - 1./3.))


class _Currents:
    def __init__(self, nominal, samples, progress, stop):
        self.progress, self.stop = progress, stop
        self.check()
        baseline, *sweep = samples
        pos, neg = [[r for r in sweep if r.branch == sign] for sign in (1, -1)]
        if (baseline.branch or any(baseline.cmd.lenses.values()) or len(sweep) != 2 * len(pos)
                or not pos or any(a.cmd != b.cmd for a, b in zip(pos, neg, strict=True))):
            raise ValueError("Current calibration needs a zero reference and matched up/down commands.")
        self.baseline, self.rows = baseline, pos + neg
        self.n = len(pos)
        shots = [baseline, *self.rows]
        i = np.array([r.current for r in shots])
        t = np.array([r.cmd.exposure_ms for r in shots]) * .001
        if not np.all(np.isfinite(i*t) & (i > 0) & (t > 0)):
            raise ValueError("Invalid beam current or exposure.")
        # The public API reports incident current, not an estimate of the
        # Poisson counts. Allow finite readout precision and one electron of
        # dose rounding. All ratios share the same reference uncertainty.
        self.target = np.log(i[1:] / i[0])
        variance = (elementary_charge / (i*t))**2 / 12 + (1.e-7)**2
        self.whiten = np.linalg.inv(np.linalg.cholesky(np.diag(variance[1:]) + variance[0]))
        self.model = Optics(nominal)
        from mlm3.column_oracle.score import prior_sigma
        self.center = np.array([0. if k == "hysteresis" else nominal[name][k] for name, k in _AXES])
        self.scale = np.array([prior_sigma(k, nominal[name]) for name, k in _AXES])
        self.model.rs.rtol = 1.e-10
        self.model.apply(baseline.cmd, {}, 0)
        # Freeze only the portion before the earliest possible C1 field tail.
        # The gun optics and part of the accelerator do not vary in this scan.
        earliest = self.center[0] - 2.5*self.scale[0] - 20*(self.center[1] + 2.5*self.scale[1])
        self.split = min(.305, .001 * earliest)
        self.prefix, _ = self.model.rs._paraxial_map(self.model.scope.source.z, self.split)
        self.iterations = {}
        self.camera = None

    def check(self):
        if self.stop is not None and self.stop.is_set():
            raise InterruptedError("Stopped during L3 current calibration.")

    def area(self, row, params):
        """Source-angle area at fixed pupil diameter varies as 1 / |det B|."""
        self.check()
        self.model.apply(row.cmd, params, row.branch)
        tail, _ = self.model.rs._paraxial_map(self.split, self.model.elements[AP].z)
        return abs(np.linalg.det((tail @ self.prefix)[:2, 2:]))

    def params(self, x):
        return _pack(self.center + self.scale * x)

    def predict(self, x, subset):
        params = self.params(x)
        reference = self.area(self.baseline, params)
        return np.log(reference / np.array([self.area(self.rows[j], params) for j in subset]))

    def radius(self, x, rows):
        params = self.params(x)
        radii = []
        for r in rows:
            self.check()
            finite = self.model.predict(r.cmd, params, r.branch)[2]
            radii.append(_pixel_radius(finite, r.cmd.binning))
        return np.array(radii)

    def constrain_scale(self, x):
        # A simultaneous rescaling of lengths and inverse rescaling of gains
        # barely changes current ratios. Resolve that weak direction with a
        # first-order camera correction near the current-only solution.
        rows = [r for r in self.rows if r.cmd.lenses[C1] and r.y[2] > 160.]
        rows = sorted(rows, key=lambda r: -r.y[2])[:12]
        if not rows:
            return
        if self.progress:
            self.progress(0, 1, "L3  /  measuring absolute scale from spot radii")
        measured = np.array([r.y[2] for r in rows])
        dose = np.array([r.current * r.cmd.exposure_ms * .001 / elementary_charge for r in rows])
        sigma = np.hypot(.15, measured * np.sqrt((1.e-6 + 1./dose)/12.))
        base = self.radius(x, rows)
        jac = np.empty((len(rows), len(x)))
        for i, delta in enumerate(np.eye(len(x)) * .001):
            jac[:, i] = (self.radius(x + delta, rows) - base)/(.001 * sigma)
        self.camera = (x, jac, (base - measured)/sigma, rows, sigma)

    def refine(self, x, stage):
        n = self.n
        static, hysteresis = stage == "static", stage == "hysteresis"
        active = np.arange(7) if static else np.arange(7, 9) if hysteresis else np.arange(9)
        indices = np.arange(n if static else 2*n)
        # Geometric means cancel first-order hysteresis. Differences isolate
        # the branch term. Restore both raw log ratios for final refinement.
        if static:
            op = np.eye(n) / 1.e-3
            target = (self.target[:n] + self.target[n:]) / 2
        elif hysteresis:
            op = np.c_[np.eye(n), -np.eye(n)] / 1.e-5
            target = self.target
        else:
            op, target = self.whiten, self.target

        def full(v):
            result = x.copy()
            result[active] = v
            return result

        def residual(v):
            r = op @ (self.predict(full(v), indices) - target)
            if self.camera is not None:
                center, matrix, offset, *_ = self.camera
                r = np.r_[r, matrix @ (v-center) + offset]
            return np.r_[r, v]

        def jac(v):
            j = np.zeros((len(indices), len(active)))
            for k, a in enumerate(active):
                name, _ = _AXES[a]
                use = [i for i in indices if name == AP or self.rows[i].cmd.lenses[name]]
                d = np.zeros_like(v)
                d[k] = 6.e-4
                j[use, k] = (self.predict(full(v+d), use) - self.predict(full(v-d), use)) / (2*d[k])
            count = self.iterations[stage] = self.iterations.get(stage, 0) + 1
            if self.progress:
                self.progress(count, count+1, f"L3  /  condenser {stage} fit  /  iteration {count}")
            a = op @ j
            if self.camera is not None:
                a = np.vstack([a, self.camera[1]])
            return np.vstack([a, np.eye(len(v))])

        low = np.where(active >= 7, .0005 / .002, -2.5)
        # Full bounded Gauss-Newton steps can cross the narrow curved valley
        # of correlated gains and widths. Retain the trust-region fallback
        # for hard cases where linearized steps stop improving the fit.
        best, cost = x[active].copy(), np.inf
        v = best
        for _ in range(10):
            r = residual(v)
            err = np.linalg.norm(r)
            if err < cost:
                best, cost = v, err
            a = jac(v)
            if stage == "joint" and err < 8.:
                break
            step = lsq_linear(a, -r, bounds=(low-v, 2.5-v), method="bvls").x
            # A small change along the weak scale direction can still move
            # a high-precision current by several readout standard deviations.
            if np.linalg.norm(step) < 5.e-5 and (self.camera is None or np.linalg.norm(a @ step) < .05):
                break
            v = np.clip(v + step/max(1., max(abs(step))/1.3), low, 2.5)
        else:
            fit = least_squares(residual, best, jac=jac, bounds=(low, 2.5),
                                max_nfev=120, xtol=1.e-6, ftol=1.e-7)
            if not fit.success:
                raise RuntimeError(f"L3 condenser {stage} fit failed. {fit.message}")
            v, r, a = fit.x, fit.fun, fit.jac
        return full(v), (r[:-len(v)], a[:-len(v)])

    def diagnostics(self, x):
        predicted = self.predict(x, range(len(self.rows)))
        initial = self.predict(np.zeros_like(x), range(len(self.rows)))
        ref = self.baseline.current
        radii = []
        if self.camera is not None:
            _, _, _, rows, sigma = self.camera
            for row, estimate, sd in zip(rows, self.radius(x, rows), sigma, strict=True):
                radii.append(dict(c1=row.cmd.lenses[C1], c2=row.cmd.lenses[C2], branch=row.branch,
                                  measured_um=float(row.y[2]), predicted_um=float(estimate),
                                  sigma_um=float(sd)))

        def rms_error(log_ratios):
            return float(np.sqrt(np.mean(np.expm1(log_ratios - self.target)**2)))

        return dict(iterations=self.iterations, predictions=self.model.calls, samples=1+len(predicted),
                    columns=[".".join(axis) for axis in _AXES], current_reference_A=ref,
                    shared_radius_scale_sd=float(_RADIUS_SCALE_SD),
                    nominal_current_relative_rms=rms_error(initial),
                    fitted_current_relative_rms=rms_error(predicted),
                    radius_comparisons=radii,
                    current_comparisons=[
                        dict(c1=r.cmd.lenses[C1], c2=r.cmd.lenses[C2], branch=r.branch,
                             measured_A=r.current, predicted_A=float(ref*np.exp(y)))
                        for r, y in zip(self.rows, predicted, strict=True)])


def solve_currents(nominal, singles, progress=None, stop=None):
    """Normalize the source intensity within this column, then separate branch effects."""
    problem = _Currents(nominal, singles, progress, stop)
    x, _ = problem.refine(np.zeros(9), "static")
    x[7:] = .00275 / .002
    x, _ = problem.refine(x, "hysteresis")
    x, (residual, data) = problem.refine(x, "joint")
    problem.constrain_scale(x)
    if problem.camera is not None:
        x, (residual, data) = problem.refine(x, "absolute scale")
    reduced = float(residual @ residual / max(1, data.shape[0]-9))
    inflation = max(1., reduced)
    cov = np.linalg.inv(np.eye(9) + data.T @ data / inflation)
    if problem.camera is not None:
        # Propagate an external scale calibration error through the fitted
        # normal equations. A common shift in the pupil radius mostly moves
        # the three axial positions together, unlike independent shot noise.
        _, jac, _, rows, sigma = problem.camera
        shift = _RADIUS_SCALE_SD * np.array([r.y[2] for r in rows]) / sigma
        response = cov @ (jac.T @ shift) / inflation
        cov += np.outer(response, response)
    sd = problem.scale * np.sqrt(np.diag(cov))
    diag = problem.diagnostics(x)
    diag.update(reduced_chi2=reduced, covariance_prior_units=cov.tolist())
    return problem.params(x), _pack(sd), diag
