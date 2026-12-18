"""Shared inverse model for the L2 and L3 beam steering experiments."""

from collections.abc import Mapping
from dataclasses import replace
from math import isfinite
from numbers import Real
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares, lsq_linear, OptimizeResult

from titan_app.calibration.calibration_ml import LENS_KEYS, features, prepare
from titan_app.calibration.calibration_optics import Optics
from titan_app.calibration.calibration_plan import OPTICS, STEER, GUN, C2, C3, P1, P2
from titan_app.solvers.l1_protocol import write_json
from titan_app.resources import wait_for_capacity


def check_stop(stop):
    if stop is not None and stop.is_set():
        raise InterruptedError("Stopped during optical calibration.")
    wait_for_capacity(stop)


def normalize(rows, *, effective_only=()):
    """Match equal excitations from opposite directions before estimating static fields."""
    def key(r):
        return (r.group, r.mode, tuple(sorted(r.cmd.lenses.items())),
                tuple(sorted((n, tuple(v)) for n, v in r.cmd.deflectors.items())))
    falling = {key(r): r for r in rows if r.branch < 0}
    out = []
    for r in rows:
        if any(r.cmd.lenses.get(n) for n in effective_only):
            if r.branch != 1:
                raise ValueError("Effective gain requires ascending measurements.")
            # Keep the approach for any other energized lens, e.g. C2 on anchors.
            out.append(r)
            continue
        if r.branch == 0:
            out.append(r)
        if r.branch > 0:
            t = falling.pop(key(r))
            if r.cmd != t.cmd:
                raise ValueError("Hysteresis controls do not match.")
            out.append(replace(r, branch=0, y=(r.y + t.y)/2, sigma=np.hypot(r.sigma, t.sigma)/2))
    if falling:
        raise ValueError("Unmatched falling branches.")
    return out


def _checked_hysteresis(level, effective_only, observations):
    """Validate independent estimates in fractional field units before fitting."""
    if observations is None:
        return {}
    if not isinstance(observations, Mapping):
        raise ValueError("Expected a mapping of lenses to hysteresis measurements.")
    if observations and (level != "L3" or effective_only):
        raise ValueError("Independent hysteresis constraints require a full L3 calibration.")
    checked = {}
    for name, pair in observations.items():
        if (name not in (C3, P1, P2) or not isinstance(pair, (list, tuple)) or len(pair) != 2
                or not all(isinstance(v, Real) and not isinstance(v, bool) and isfinite(v) for v in pair)
                or not .0005 <= pair[0] <= .005 or pair[1] <= 0.):
            raise ValueError(f"Invalid hysteresis measurement for {name}.")
        checked[name] = tuple(map(float, pair))
    return checked


class Calibration:
    # Only precise L3 joint fits allocate a second integrator.
    gun_model = None

    def __init__(self, meta, rows, base, progress, stop):
        self.meta, self.rows, self.base = meta, rows, base
        self.progress, self.stop = progress, stop
        self.nominal = meta["nominal"]
        self.model = Optics(self.nominal)
        self.prior_calls = 0
        from mlm3.column_oracle.score import prior_sigma
        self.names = OPTICS + STEER + ((GUN,) if meta["level"] == "L3" else ())
        self.axes = [(n, k) for n in self.names for k in meta["hidden"][n] if k != "hysteresis"]
        self.ref = np.array([self.nominal[n][k] for n, k in self.axes])
        self.scale = np.array([prior_sigma(k, self.nominal[n]) for n, k in self.axes])
        self.report = {}
        self.images = meta.get("version") == 4
        self.corrections = {}
        self.effective_only = ()

    def unpack(self, x):
        params = self.base | {n: {} for n in self.names}
        for n in self.effective_only:
            params[n]["hysteresis"] = 0.
        for (name, key), value in zip(self.axes, self.ref + x*self.scale, strict=True):
            params[name][key] = float(value)
        return params

    def _integrator(self, r):
        # Select by the physical controls, so a centroid and every one of its
        # partial derivatives use the same integrator and ray-bundle cache.
        if self.gun_model is not None and any(r.cmd.deflectors.get(GUN, ())):
            return self.gun_model
        return self.model

    def predict_row(self, r, params):
        if r.group == "diffraction":
            from titan_app.imaging.image_diffraction import diffraction_predict
            return diffraction_predict(self.model, r.cmd, params, r.branch)
        if r.group == "radius":
            from titan_app.imaging.image_radius import radius_predict
            return radius_predict(self.model, r.cmd, params, r.branch)
        return self._integrator(r).predict(r.cmd, params, r.branch) + self.corrections.get(id(r), 0.)

    def correct(self, x, rows):
        # Recompute at each new solution, holding this small correction
        # fixed within one local linearization to limit integration cost.
        params = self.unpack(x)
        for r in rows:
            if r.group == "radius":
                from titan_app.imaging.image_radius import refine_radius
                refine_radius(self.model, r, params)
            elif r.group != "diffraction":
                check_stop(self.stop)
                self.corrections[id(r)] = self._integrator(r).energy_correction(r.cmd, params, r.branch)


    def residual(self, x, rows):
        check_stop(self.stop)
        params = self.unpack(x)
        return np.array([(self.predict_row(r, params) - r.y)/r.sigma for r in rows])

    def init(self, rows, db):
        x = np.zeros(len(self.axes))
        drift = {}
        for r in rows:
            if r.mode != "drift":
                continue
            name = r.group
            drift[name] = complex(*r.y[:2])/r.cmd.deflectors[name][0]
            if name not in self.names:
                continue
            ratio = complex(*r.y[:2])/complex(*self.model.predict(r.cmd, self.base)[:2])
            i = self.axes.index((name, "gain_mT_per_unit"))
            x[i] = (abs(ratio)**(1/3 if name == GUN else 1) - 1)*self.ref[i]/self.scale[i]
            if name == GUN and self.meta.get("compact"):
                x[i] = (self.meta["gun_gain_prediction"] - self.ref[i]) / self.scale[i]
            j = self.axes.index((name, "rotation_deg"))
            x[j] = np.angle(ratio, deg=True)/self.scale[j]
        x = np.clip(x, -2.49, 2.49)
        if db is None:
            return x
        models = prepare(self.nominal, rows[0].cmd, db, self.progress, self.stop,
                         reduced_c3=self.meta.get("reduced_c3", False),
                         observed=rows if self.meta.get("steering_retries") else None)
        for name, model in models.items():
            block = [r for r in rows if r.group == name]
            if any(not drift.get(r.mode) for r in block):
                continue
            data = features([(r.cmd, r.y) for r in block], drift)
            ids = [self.axes.index((name, k)) for k in LENS_KEYS]
            trial = x.copy()
            trial[ids] = np.clip(model.predict(data), -2.49, 2.49)
            before = np.linalg.norm(self.residual(x, block))
            after = np.linalg.norm(self.residual(trial, block))
            if after < before:
                x = trial
            self.report[name] = dict(model.metrics, selected=bool(after < before),
                                     base_norm=float(before), learned_norm=float(after))
        return x

    def refine(self, x, rows, title, active=None, *, hysteresis_constraints=None):
        """Assemble derivatives only for energised optics, in units of the published priors."""
        # One independent, whitened scalar residual per lens. The ordinary
        # prior stays at the end of the vector, separately from camera rows.
        if hysteresis_constraints:
            if active is not None:
                raise ValueError("Hysteresis constraints belong to the joint fit.")
            extra = np.zeros((len(hysteresis_constraints), len(x)))
            target = np.empty(len(extra))
            for j, (name, (mean, sd)) in enumerate(hysteresis_constraints.items()):
                i = self.axes.index((name, "hysteresis"))
                extra[j, i] = self.scale[i] / sd
                target[j] = (mean - self.ref[i]) / sd
        if active is None:
            active = np.arange(len(x))
        initial = x.copy()
        def full(v):
            out = initial.copy()
            out[active] = v
            return out

        def loss(v):
            measured = self.residual(full(v), rows).ravel()
            if hysteresis_constraints:
                return np.r_[measured, extra @ v - target, v]
            return np.r_[measured, v]

        mask = []
        for i in active:
            name, _ = self.axes[i]
            mask.append([j for j, r in enumerate(rows) if r.cmd.lenses.get(name, 0.)
                         or any(r.cmd.deflectors.get(name, ()))])
        steps = 0
        def jac(v, baseline=None):
            nonlocal steps
            matrix = np.zeros((len(rows), 3, len(v)))
            for j, indices in enumerate(mask):
                block = [rows[i] for i in indices]
                if not block:
                    continue
                delta = np.zeros_like(v)
                name, field = self.axes[active[j]]
                if self.gun_model is not None and (name in (GUN, P2) or baseline is None):
                    # Avoid extrapolating the physics outside the prior box at a
                    # boundary. Use the actual secant width for a clipped pair.
                    h = (.05 if field == "z_mm" else .01) if name == GUN else .001
                    plus, minus = v.copy(), v.copy()
                    plus[j] = min(v[j]+h, high[j])
                    minus[j] = max(v[j]-h, low[j])
                    matrix[indices,:,j] = (self.residual(full(plus), block) -
                                            self.residual(full(minus), block))/(plus[j]-minus[j])
                elif name == GUN and self.meta.get("compact"):
                    # The fine single-sided step is smaller than integration noise
                    # for the upstream gun. Differentiate across a resolvable shift.
                    h = .05 if field == "z_mm" else .01
                    delta[j] = h
                    matrix[indices, :, j] = (self.residual(full(v+delta), block) -
                                              self.residual(full(v-delta), block)) / (2*h)
                elif baseline is not None:
                    name, field = self.axes[active[j]]
                    if field == "hysteresis" and len(active) == len(v) == len(self.axes):
                        # Gain and hysteresis enter only through g*(1 + sign*h).
                        g = self.axes.index((name, "gain"))
                        gain = self.ref[g]+v[g]*self.scale[g]
                        h = v[j]*self.scale[j]
                        sign = np.array([r.branch for r in block])
                        factor = sign*gain*self.scale[j]/((1.+sign*h)*self.scale[g])
                        matrix[indices,:,j] = matrix[indices,:,g]*factor[:,None]
                    else:
                        delta[j] = .0002
                        if self.gun_model is not None and v[j]+delta[j] > high[j]:
                            delta[j] *= -1.
                        matrix[indices,:,j] = (self.residual(full(v+delta), block) -
                                               baseline[indices])/delta[j]
                else:
                    delta[j] = .001
                    matrix[indices, :, j] = (self.residual(full(v+delta), block) -
                                             self.residual(full(v-delta), block))/(2*delta[j])
            steps += 1
            if self.progress:
                self.progress(steps, steps+1, f"{title}  /  iteration {steps}")
            camera = matrix.reshape(-1, len(v))
            if hysteresis_constraints:
                return np.vstack((camera, extra, np.eye(len(v))))
            return np.vstack((camera, np.eye(len(v))))

        low = np.array([0.0005/.002 if self.axes[i][1] == "hysteresis" else -2.5 for i in active])
        high = np.full(len(active), 2.5)
        for j, i in enumerate(active):
            name, key = self.axes[i]
            if name in self.effective_only and key == "gain":
                # At the top of the physical gain prior, g_up can still be 0.5% higher.
                high[j] += .005 * (self.ref[i] / self.scale[i] + 2.5)
        if self.images:
            v = x[active].copy()
            if self.gun_model is not None:
                v = np.clip(v, low, high)
            f = loss(v)
            starting_norm = float(np.linalg.norm(f))
            for _ in range(10):
                a = jac(v, f[:3*len(rows)].reshape(-1,3))
                d = lsq_linear(a, -f, bounds=(low-v, high-v), method="bvls").x
                if np.linalg.norm(a@d) < .035:
                    return full(v), OptimizeResult(x=v, jac=a, fun=f, njev=steps,
                                                   message="Small predicted residual change",
                                                   initial_norm=starting_norm)
                for factor in (1., .5, .25, .125):
                    trial = np.clip(v+factor*d,low,high)
                    new = loss(trial)
                    if np.linalg.norm(new) < np.linalg.norm(f):
                        v, f = trial, new
                        break
                else:
                    break
            x = full(v)
        fit = least_squares(loss, x[active], jac=jac, bounds=(low, high),
                            ftol=2e-7, xtol=2e-6, max_nfev=120)
        if not fit.success:
            raise RuntimeError(f"{title} did not converge. {fit.message}")
        if self.gun_model is not None:
            fit.initial_norm = starting_norm
            if (not np.isfinite(fit.fun).all() or not np.isfinite(fit.jac).all()
                    or np.any(fit.x < low) or np.any(fit.x > high)
                    or np.linalg.norm(fit.fun) > np.linalg.norm(f) * (1.+1.e-10)):
                raise ValueError("Invalid or uphill precision fit.")
        return full(fit.x), fit

    def solve(self, db, warm=None, *, effective_only=(), hysteresis_constraints=None, precise_joint=False):
        """Fit ascending gains alone, or add independent (h, sigma) pairs to a full L3 fit."""
        self.effective_only = tuple(effective_only)
        constraints = _checked_hysteresis(self.meta["level"], self.effective_only, hysteresis_constraints)
        if precise_joint and (not self.images or self.meta["level"] != "L3" or self.effective_only):
            raise ValueError("Precise joint integration requires a full L3 camera fit.")
        if self.effective_only:
            selected = set(self.effective_only)
            if (self.meta["level"] != "L3" or warm is not None
                    or len(selected) != len(self.effective_only) or not selected <= {C3, P1, P2}):
                raise ValueError("Expected distinct C3/P1/P2 lenses and a fresh L3 fit.")
            for r in self.rows:
                if r.branch != 1 and any(r.cmd.lenses.get(n) for n in selected):
                    raise ValueError("Effective gain requires ascending measurements.")
        live = [r for r in self.rows if r.group != "holdout"]
        if not live:
            raise ValueError("No usable calibration measurements remain after acquisition.")
        if any(not any(r.cmd.lenses.get(n) for r in live) for n in self.effective_only):
            raise ValueError("A requested effective gain has no ascending measurement.")
        static = normalize([r for r in live if r.group not in ("diffraction", "radius")],
                           effective_only=self.effective_only)
        if warm is None:
            x = self.init(static, db)
            x, fit = self.refine(x, static, "Static calibration")
            stages = dict(static_iterations=fit.njev)
        else:
            if not self.images or warm['seed'] != self.meta['seed'] or warm['level'] != 'L3':
                raise ValueError("Warm start belongs to a different series.")
            x = np.zeros(len(self.axes))
            stages = dict(warm_start=warm['acquisitions'])
        if self.meta["level"] == "L3":
            # Recover branch-dependent fractional gain only after the static model is fitted.
            size = len(x)
            magnetic = [n for n in OPTICS if n not in self.effective_only]
            self.axes.extend((n, "hysteresis") for n in magnetic)
            self.ref = np.r_[self.ref, np.zeros(len(magnetic))]
            self.scale = np.r_[self.scale, np.full(len(magnetic), .002)]
            x = np.r_[x, np.full(len(magnetic), 1.375)]
            if warm is None:
                x, fit = self.refine(x, [r for r in live if r.group != "radius"],
                                     "Hysteresis", np.arange(size, len(x)))
                stages["hysteresis_iterations"] = fit.njev
            else:
                values = np.array([warm['estimates'][n][k][0] for n,k in self.axes])
                x = (values-self.ref)/self.scale
            if precise_joint:
                # Keep the static and hysteresis initialisation unchanged. Start
                # separate caches before evaluating the fixed energy corrections.
                self.prior_calls = self.model.calls
                self.model = Optics(self.nominal)
                self.model.rs.rtol = 1.e-10
                self.gun_model = Optics(self.nominal)
                self.gun_model.rs.rtol = 1.e-12
                x = np.clip(x, np.r_[np.full(size, -2.5), np.full(len(magnetic), .25)], 2.5)
            if self.images:
                self.correct(x, self.rows)
            x, fit = self.refine(x, live, "Joint calibration", hysteresis_constraints=constraints)
            stages["joint_iterations"] = fit.njev
            if precise_joint:
                stages.update(joint_rtol=self.model.rs.rtol, gun_rtol=self.gun_model.rs.rtol,
                              gun_rows=sum(self._integrator(r) is self.gun_model for r in live
                                           if r.group not in ("diffraction", "radius")),
                              joint_stop=str(fit.message), initial_norm=fit.initial_norm,
                              final_norm=float(np.linalg.norm(fit.fun)))
        # Calibration mismatch and shared image errors apply to camera
        # measurements only. Independent hysteresis has its own uncertainty.
        n_camera = 3*len(live)
        data = fit.jac[:n_camera]
        chi2 = float((fit.fun[:n_camera]**2).sum()/max(1, n_camera - len(x)))
        inflation = max(1., chi2)
        precision = np.eye(len(x)) + data.T@data/inflation
        if constraints:
            observed = fit.jac[n_camera:-len(x)]
            precision += observed.T @ observed
        cov = np.linalg.inv(precision)
        # Shared model errors are not independent shot noise. Model common
        # diameter calibration, the radius under each C2 drive and a residual
        # mapping shift for each gun amplitude. Repeated branches share these
        # errors. Propagate the shifts through the fitted normal equations.
        modes = {}
        for i, r in enumerate(live):
            def add(key, coordinate, shift):
                mode = modes.setdefault(key, np.zeros(3*len(live)))
                mode[3*i+coordinate] = shift/r.sigma[coordinate]
            if r.group in ("diffraction", "radius"):
                continue
            add("radius", 2, (.00012 if self.images else .001) * r.y[2])
            if r.cmd.lenses.get(C2, 0.):
                add(("entrance", r.cmd.lenses[C2]), 2, (.0002 if self.images else .002) * r.y[2])
            if r.group == C3:
                for j in range(2):
                    add(("gun", r.cmd.deflectors[GUN][0], j), j, .12 if self.images else 1.5)
        sensitivity = cov @ data.T @ np.stack(list(modes.values()), axis=1) / inflation
        cov += sensitivity @ sensitivity.T
        sigma = np.sqrt(np.diag(cov))*self.scale
        diag = dict(stages=stages, response_models=self.report, reduced_chi2=chi2,
                    optical_rank=int(np.linalg.matrix_rank(data)), optical_dimension=len(x),
                    shared_error_modes=len(modes),
                    optical_columns=[".".join(axis) for axis in self.axes],
                    optical_covariance_prior_units=cov.tolist(),
                    near_bounds=[".".join(self.axes[i]) for i in np.flatnonzero(abs(x) > 2.48)])
        widths = dict(zip(self.axes, sigma))
        if constraints:
            diag["hysteresis_constraints"] = {}
            for name, (mean, sd) in constraints.items():
                i = self.axes.index((name, "hysteresis"))
                fitted = float(self.ref[i] + self.scale[i]*x[i])
                diag["hysteresis_constraints"][name] = dict(
                    mean=mean, sigma=sd, fitted=fitted, residual_sigma=(fitted-mean)/sd)
        if self.effective_only:
            # Preserve the submission layout, without claiming a measured uncertainty.
            diag["ascending_effective_gains"] = list(self.effective_only)
            widths.update({(n, "hysteresis"): .002 for n in self.effective_only})
        return self.unpack(x), widths, diag

    def comparisons(self, params):
        for row in self.rows:
            check_stop(self.stop)
            q = self.predict_row(row, params)
            nominal = self.predict_row(replace(row, branch=0), {})
            yield dict(group=row.group, mode=row.mode, branch=row.branch, lenses=row.cmd.lenses,
                       xy_um=row.y[:2].tolist(), predicted_um=q[:2].tolist(), nominal_um=nominal[:2].tolist(),
                       radius_um=row.y[2], predicted_radius_um=q[2], sigma_um=row.sigma.tolist(),
                       even_um=None if row.even is None else row.even.tolist(), residual_um=float(np.linalg.norm(q[:2]-row.y[:2])),
                       nominal_residual_um=float(np.linalg.norm(nominal[:2]-row.y[:2])))


def solve(folder, archive, team, progress, stop, db, upstream=None, warm=None, *,
          effective_only=(), hysteresis_constraints=None, precise_joint=False):
    start = perf_counter()
    meta, measured, rows, singles = archive
    level = meta["level"]
    check_stop(stop)
    if not team.strip():
        raise ValueError("A non-empty team name is required.")
    if progress:
        progress(0, 1, f"{level}  /  measuring beam response")
    base, upstream_sd, info = {}, {}, {}
    if upstream:
        base, upstream_sd, info = upstream(meta["nominal"], singles, progress=progress, stop=stop)
    problem = Calibration(meta, rows, base, progress, stop)
    params, sigma, diagnostics = problem.solve(db, warm, effective_only=effective_only,
                                               hysteresis_constraints=hysteresis_constraints,
                                               precise_joint=precise_joint)
    from mlm3.column_oracle.score import prior_sigma
    estimates, labels = {}, {}
    for n, keys in meta["hidden"].items():
        estimates[n] = {}
        for k in keys:
            sd = float(upstream_sd[n][k] if n in upstream_sd else sigma[n, k])
            v = float(params[n][k])
            if not (np.isfinite([sd, v]).all() and sd > 0):
                raise ValueError(f"Invalid fit for {n}.{k}")
            estimates[n][k] = [v, sd]
            u = sd/prior_sigma(k, meta["nominal"][n])
            labels[f"{n}.{k}"] = "well" if u < .1 else "coarse" if u < .5 else "not"
    sub = dict(team=team, level=level, seed=meta["seed"], acquisitions=meta["acquisitions"],
               estimates=estimates, identifiability=labels)
    comparisons = list(problem.comparisons(params))
    gun_calls = problem.gun_model.calls if problem.gun_model is not None else 0
    diagnostics.update(frames=measured, comparisons=comparisons, upstream=info,
                       predictions=problem.prior_calls+problem.model.calls+gun_calls, seconds=perf_counter()-start)
    check_stop(stop)
    write_json(Path(folder) / "diagnostics.json", diagnostics)
    write_json(Path(folder) / "submission.json", sub)
    if progress:
        progress(1, 1, f"{level}  /  calibration and validation complete")
    print(level, meta["seed"], len(labels), "parameters", diagnostics["stages"],
          "reduced chi-square", round(diagnostics["reduced_chi2"], 2))
    for r in comparisons:
        if r["group"] == "holdout":
            print(f"{r['mode']} nominal {r['nominal_residual_um']:.3f}, fitted {r['residual_um']:.3f} um")
    return sub
