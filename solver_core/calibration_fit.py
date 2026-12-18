"""Shared inverse model for the L2 and L3 beam steering experiments."""

from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares, lsq_linear, OptimizeResult

from .calibration_ml import LENS_KEYS, features, prepare
from .calibration_optics import Optics
from .calibration_plan import OPTICS, STEER, GUN, C2, C3
from .l1_protocol import write_json
from .l3_practice import HYSTERESIS_SIGMA, practice_prior


def check_stop(stop):
    if stop is not None and stop.is_set():
        raise InterruptedError("Stopped during optical calibration.")


def normalize(rows):
    """Match equal excitations from opposite directions before estimating static fields."""
    def key(r):
        return (r.group, r.mode, tuple(sorted(r.cmd.lenses.items())),
                tuple(sorted((n, tuple(v)) for n, v in r.cmd.deflectors.items())))
    falling = {key(r): r for r in rows if r.branch < 0}
    out = []
    for r in rows:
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


class Calibration:
    optics = OPTICS
    steering = STEER
    fit_gun = True

    def __init__(self, meta, rows, base, progress, stop):
        self.meta, self.rows, self.base = meta, rows, base
        self.progress, self.stop = progress, stop
        self.nominal = meta["nominal"]
        self.model = Optics(self.nominal)
        from .public_design import prior_sigma
        self.names = self.optics + self.steering + ((GUN,) if self.fit_gun and meta["level"] == "L3" else ())
        self.axes = [(n, k) for n in self.names for k in meta["hidden"][n] if k != "hysteresis"]
        self.ref = np.array([self.nominal[n][k] for n, k in self.axes])
        self.scale = np.array([prior_sigma(k, self.nominal[n]) for n, k in self.axes])
        self.report = {}
        self.images = meta.get("version") == 4
        self.corrections = {}

    def unpack(self, x):
        params = self.base | {n: {} for n in self.names}
        for (name, key), value in zip(self.axes, self.ref + x*self.scale, strict=True):
            params[name][key] = float(value)
        return params

    def predict_row(self, r, params):
        if r.group == "diffraction":
            from .image_diffraction import diffraction_predict
            return diffraction_predict(self.model, r.cmd, params, r.branch)
        if r.group == "radius":
            from .image_radius import radius_predict
            return radius_predict(self.model, r.cmd, params, r.branch)
        return self.model.predict(r.cmd, params, r.branch) + self.corrections.get(id(r), 0.)

    def correct(self, x, rows):
        # Recompute at each new solution, holding this small correction
        # fixed within one local linearization to limit integration cost.
        params = self.unpack(x)
        for r in rows:
            if r.group == "radius":
                from .image_radius import refine_radius
                refine_radius(self.model, r, params)
            elif r.group != "diffraction":
                check_stop(self.stop)
                self.corrections[id(r)] = self.model.energy_correction(r.cmd, params, r.branch)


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
        models = prepare(self.nominal, rows[0].cmd, db, self.progress, self.stop)
        for name, model in models.items():
            if name not in self.optics:
                continue
            block = [r for r in rows if r.group == name]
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

    def refine(self, x, rows, title, active=None):
        """Assemble derivatives only for energised optics, in units of the published priors."""
        if active is None:
            active = np.arange(len(x))
        initial = x.copy()
        def full(v):
            out = initial.copy()
            out[active] = v
            return out

        def loss(v):
            return np.r_[self.residual(full(v), rows).ravel(), v]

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
                if name == GUN and self.meta.get("compact"):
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
                        matrix[indices,:,j] = (self.residual(full(v+delta), block) -
                                               baseline[indices])/delta[j]
                else:
                    delta[j] = .001
                    matrix[indices, :, j] = (self.residual(full(v+delta), block) -
                                             self.residual(full(v-delta), block))/(2*delta[j])
            steps += 1
            if self.progress:
                self.progress(steps, steps+1, f"{title}  /  iteration {steps}")
            return np.vstack((matrix.reshape(-1, len(v)), np.eye(len(v))))

        low = np.array([0.0 if self.axes[i][1] == "hysteresis" else -2.5 for i in active])
        if self.images:
            v = x[active].copy()
            f = loss(v)
            for _ in range(10):
                a = jac(v, f[:-len(v)].reshape(-1,3))
                d = lsq_linear(a, -f, bounds=(low-v, 2.5-v), method="bvls").x
                if np.linalg.norm(a@d) < .035:
                    return full(v), OptimizeResult(x=v, jac=a, fun=f, njev=steps)
                for factor in (1., .5, .25, .125):
                    trial = np.clip(v+factor*d,low,2.5)
                    new = loss(trial)
                    if np.linalg.norm(new) < np.linalg.norm(f):
                        v, f = trial, new
                        break
                else:
                    break
            x = full(v)
        fit = least_squares(loss, x[active], jac=jac, bounds=(low, 2.5),
                            ftol=2e-7, xtol=2e-6, max_nfev=120)
        if not fit.success:
            raise RuntimeError(f"{title} did not converge. {fit.message}")
        return full(fit.x), fit

    def solve(self, db, warm=None):
        live = [r for r in self.rows if r.group != "holdout"]
        static = normalize([r for r in live if r.group not in ("diffraction", "radius")])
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
            self.axes.extend((n, "hysteresis") for n in self.optics)
            self.ref = np.r_[self.ref, np.zeros(len(self.optics))]
            self.scale = np.r_[self.scale, np.full(len(self.optics), HYSTERESIS_SIGMA)]
            x = np.r_[x, np.full(len(self.optics), practice_prior().mean / HYSTERESIS_SIGMA)]
            if warm is None:
                x, fit = self.refine(x, [r for r in live if r.group != "radius"],
                                     "Hysteresis", np.arange(size, len(x)))
                stages["hysteresis_iterations"] = fit.njev
            else:
                values = np.array([warm['estimates'][n][k][0] for n,k in self.axes])
                x = (values-self.ref)/self.scale
            if self.images:
                self.correct(x, self.rows)
            x, fit = self.refine(x, live, "Joint calibration")
            stages["joint_iterations"] = fit.njev
        data = fit.jac[:-len(x)]
        chi2 = float((fit.fun[:-len(x)]**2).sum()/max(1, data.shape[0] - len(x)))
        inflation = max(1., chi2)
        cov = np.linalg.inv(np.eye(len(x)) + data.T@data/inflation)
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
        return self.unpack(x), dict(zip(self.axes, sigma)), diag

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


def solve(folder, archive, team, progress, stop, db, upstream=None, warm=None):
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
        if "_open_reference" in meta:
            from .aperture_update import apply
            base, upstream_sd, info = apply(meta["nominal"], base, upstream_sd, info, meta["_open_reference"])
    problem = Calibration(meta, rows, base, progress, stop)
    params, sigma, diagnostics = problem.solve(db, warm)
    from .public_design import prior_sigma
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
    diagnostics.update(frames=measured, comparisons=comparisons, upstream=info,
                       predictions=problem.model.calls, seconds=perf_counter()-start)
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
