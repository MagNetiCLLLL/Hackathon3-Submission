"""Solve L1 from camera data. Use 'run' to collect, 'fit' to replay without a challenge."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from titan_app.environment import configure
from titan_app.resources import wait_for_capacity
from titan_app.solvers.l1_measure import read_run
from titan_app.solvers.l1_optics import BeamModel
from titan_app.solvers.l1_protocol import COILS, LENSES, collect, protocol, write_json

COMPONENTS = LENSES + COILS
TEAM = "Titan L1"
TRAINING_ROWS = 256


def _check_stop(stop):
    if stop is not None and stop.is_set():
        raise InterruptedError("L1 fit stopped.")
    wait_for_capacity(stop)


def pretrain(nominal, hidden, defaults, db, progress=None, stop=None, *, size=TRAINING_ROWS):
    """Populate six independent response libraries without opening a challenge."""
    _check_stop(stop)
    commands = [s for s in protocol(defaults) if s.sign == 1]
    problem = Inverse(dict(nominal=nominal, hidden=hidden), commands, progress=progress, stop=stop)
    return [problem.regressor(name, ids, rows, db, size=size)[0] for name, ids, rows in problem.blocks()]


class Inverse:
    """Fit in units of the public prior standard deviations."""

    def __init__(self, meta, measurements, *, progress=None, stop=None):
        self.progress, self.stop = progress, stop
        _check_stop(stop)
        configure()
        from mlm3.column_oracle.score import prior_sigma

        nominal = meta["nominal"]
        self.axes = [(n, k) for n in COMPONENTS for k in sorted(meta["hidden"][n])]
        if len(self.axes) != 18 or set(meta["hidden"]) != set(COMPONENTS):
            raise ValueError("Expected the 18 L1 parameters.")
        self.center = np.array([nominal[n][k] for n, k in self.axes])
        self.scale = np.array([prior_sigma(k, nominal[n]) for n, k in self.axes])
        self.data = [r for r in measurements if r.group in COMPONENTS]
        if not self.data:
            raise ValueError("No usable L1 calibration pairs remain.")
        self.changed_blocks = set()
        if meta.get("steering_retries"):
            # The learned features assume matched low-field shift/tilt probes
            # and a complete drift/IL reference. Fit altered blocks directly.
            planned = protocol(self.data[0].commands)
            for name in COMPONENTS:
                expected = [s.commands for s in planned if s.group == name and s.sign == 1]
                actual = [r.commands for r in self.data if r.group == name]
                if actual != expected:
                    self.changed_blocks.add(name)
        self.model = BeamModel(nominal)
        # Only an energized element can affect a response. This sparsity is
        # exact here, since inactive L1 components have no other interactions.
        self.active = np.array([[bool(r.commands.lenses[n]) if n in LENSES
                                 else any(r.commands.deflectors[n]) for n, k in self.axes]
                                for r in self.data])

    def unpack(self, x):
        params = {n: {} for n in COMPONENTS}
        for (n, k), v in zip(self.axes, self.center + self.scale * x):
            params[n][k] = float(v)
        return params

    def predict(self, x, row_ids):
        _check_stop(self.stop)
        params = self.unpack(x)
        return np.array([self.model.predict(self.data[i].commands, params) for i in row_ids])

    def blocks(self):
        for name in COMPONENTS:
            ids = np.array([i for i, (n, k) in enumerate(self.axes) if n == name])
            rows = np.array([i for i, row in enumerate(self.data) if row.group == name], dtype=int)
            yield name, ids, rows

    def regressor(self, name, ids, rows, db, size=TRAINING_ROWS):
        """Learn the response of an isolated component. Data are shared across seeds."""
        _check_stop(self.stop)
        # Include the public design, controls and forward-model revision in the key.
        # Round float artefacts of solve_design to make the cache portable.
        design = {n: {k: round(v, 10) if isinstance(v, float) else v for k, v in ref.items()}
                  for n, ref in self.model.nominal.items()}
        signature = dict(version="glaser-ring4-xy-um-1", nominal=design,
                         axes=[self.axes[j] for j in ids], scale=self.scale[ids].tolist(),
                         commands=[asdict(self.data[i].commands) for i in rows])
        key = f"L1/{name}/" + sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        generated = 0

        def forward(values):
            nonlocal generated
            point = np.zeros(len(self.axes))
            point[ids] = values
            generated += 1
            return self.predict(point, rows).ravel()

        def update(done, total):
            if self.progress:
                self.progress(done, total, f"L1 response library | {name} | {done}/{total}")

        model = db.prepare(key, len(ids), forward, size, stop=self.stop, progress=update)
        _check_stop(self.stop)
        return key, model, generated

    def _ml_prediction(self, name, rows, model, target, initial):
        """Reduce the stored responses to stable, physically independent features."""
        from titan_app.training.response_db import ResponseModel

        def complex_xy(data):
            xy = data.reshape(-1, len(rows), 2)
            return xy[..., 0] + 1j * xy[..., 1]

        if name in LENSES:
            # Use the lowest excitation to avoid large-angle phase wrapping.
            # The zero-field signal sets the scale of each incident probe.
            design = self.unpack(np.zeros_like(self.center))
            drift = []
            for i in rows[:2]:
                cmd = self.data[i].commands
                off = replace(cmd, lenses=cmd.lenses | {name: 0.})
                drift.append(np.linalg.norm(self.model.predict(off, design)))

            def features(data):
                shift, tilt = complex_xy(data)[:, :2].T
                # In these scans the lens inverts the translated beam.
                phase = np.mod(np.angle(-shift), 2 * np.pi)
                power = np.abs(shift) + drift[0]
                position = ((tilt / shift).real * np.abs(shift) + drift[1]) / power
                return np.c_[phase, power, position]
            query = features(target)[0]
        else:
            # Use the intermediate lens, whose transfer stays away from a
            # contrast reversal over the L1 prior for both image coils.
            il = next(i for i, row in enumerate(rows) if self.data[row].mode == "IL")

            def features(data):
                z = complex_xy(data)
                drift = z[:, 0]
                return np.c_[np.abs(drift), np.angle(drift), 1 + np.abs(z[:, il] / drift)]

            query = features(target)[0]
            # Remove the change in transfer due to the fitted IL, so that
            # nominal-lens training rows apply across different columns.
            nominal = self.predict(np.zeros_like(self.center), rows)
            query[2] *= features(nominal)[0, 2] / features(initial)[0, 2]
        _check_stop(self.stop)
        inverse = ResponseModel(model.key, model.x, features(model.y), stop=self.stop)
        return np.asarray(inverse.predict(query)), inverse.metrics

    def warm_start(self, name, ids, rows, x, db):
        """Check the learned start against the exact coupled model before accepting it."""
        before = self.model.calls
        key, model, generated = self.regressor(name, ids, rows, db)
        training_calls = self.model.calls - before
        target = np.stack([self.data[i].xy for i in rows])
        sigma = np.stack([self.data[i].sigma for i in rows])
        initial = self.predict(x, rows)
        try:
            with np.errstate(divide="raise", invalid="raise", over="raise"):
                prediction, metrics = self._ml_prediction(name, rows, model, target, initial)
        except FloatingPointError:
            # A vanishing steering vector makes a phase or ratio undefined.
            # The nominal fit can still use its measured Cartesian components.
            prediction, metrics = np.empty(0), {"skipped": "Undefined steering feature"}
        nominal_error = float(np.linalg.norm((initial - target) / sigma))
        ml_error = None
        chosen = x
        if prediction.shape == ids.shape and np.isfinite(prediction).all():
            candidate = x.copy()
            candidate[ids] = np.clip(prediction, -2.5, 2.5)
            predicted = self.predict(candidate, rows)
            if np.isfinite(predicted).all():
                ml_error = float(np.linalg.norm((predicted - target) / sigma))
                if ml_error < nominal_error:
                    chosen = candidate
        info = dict(key=key, training_rows=metrics.get("samples", TRAINING_ROWS), generated_rows=generated,
                    training_predictions=training_calls, screening_predictions=self.model.calls - before - training_calls,
                    nominal_weighted_error=nominal_error, ml_weighted_error=ml_error,
                    accepted=chosen is not x, start_prior_units=chosen[ids].tolist(),
                    metrics=metrics, raw_response_metrics=model.metrics)
        return chosen, info

    def fit_block(self, x, indices, rows, max_evaluations=80):
        target = np.stack([self.data[i].xy for i in rows])
        sigma = np.stack([self.data[i].sigma for i in rows])
        def expand(values):
            v = x.copy()
            v[indices] = values
            return v

        def residual(values):
            error = (self.predict(expand(values), rows) - target) / sigma
            return np.r_[error.ravel(), values]

        def jac(values):
            v = expand(values)
            h = .0005
            deriv = np.zeros((len(rows), 2, len(indices)))
            for j, axis in enumerate(indices):
                active = self.active[rows, axis]
                if not active.any():
                    # All probes of this component were skipped. Keep its prior.
                    continue
                plus, minus = v.copy(), v.copy()
                plus[axis] += h
                minus[axis] -= h
                deriv[active, :, j] = (self.predict(plus, rows[active]) -
                                       self.predict(minus, rows[active])) / (2*h*sigma[active])
            return np.vstack((deriv.reshape(-1, len(indices)), np.eye(len(indices))))

        result = least_squares(residual, x[indices], jac=jac, bounds=(-2.5, 2.5),
                               max_nfev=max_evaluations, xtol=1e-6, ftol=1e-6)
        if not np.isfinite(result.cost) or not result.success:
            raise RuntimeError(f"Fit failed for {indices.tolist()}: {result.message}")
        return expand(result.x), result

    def solve(self, db=None):
        x = np.zeros(len(self.axes))
        blocks = {}
        total = len(COMPONENTS) + 1
        for index, (name, ids, rows) in enumerate(self.blocks()):
            _check_stop(self.stop)
            if not rows.size:
                blocks[name] = dict(skipped="No retained isolated pairs")
                continue
            before = x
            report = {}
            if name in self.changed_blocks:
                report["ml_skipped"] = "Recovered steering layout"
            elif db is not None:
                x, report = self.warm_start(name, ids, rows, x, db)
            if self.progress:
                self.progress(index, total, f"L1 refinement | {name}")
            calls = self.model.calls
            try:
                x, result = self.fit_block(x, ids, rows)
            except RuntimeError:
                if x is before:
                    raise
                # One failed learned start must not invalidate an existing acquisition.
                report["retried_nominal"] = True
                x, result = self.fit_block(before, ids, rows)
            report.update(refinement_predictions=self.model.calls - calls, evaluations=result.nfev)
            blocks[name] = report
        # Couple coil measurements to the lens calibration and propagate both
        # sources of uncertainty. Keep all held-out responses outside this fit.
        if self.progress:
            self.progress(total - 1, total, "L1 joint fit | 18 parameters")
        calls = self.model.calls
        x, result = self.fit_block(x, np.arange(len(x)), np.arange(len(self.data)))
        _check_stop(self.stop)
        jac = result.jac[:-len(x)]
        residual = result.fun[:-len(x)]
        sv = np.linalg.svd(jac, compute_uv=False)
        rank = int(np.linalg.matrix_rank(jac))
        dof = len(residual) - rank
        chi2 = float(residual @ residual / dof) if dof else None
        covariance = np.linalg.inv(np.eye(len(x)) + jac.T @ jac / max(1., chi2 or 1.))
        uncertainty = np.sqrt(covariance.diagonal())
        diagnostics = dict(rank=rank, singular_values=sv.tolist(),
                           ml_enabled=db is not None, blocks=blocks,
                           joint_predictions=self.model.calls - calls, joint_evaluations=result.nfev,
                           reduced_chi2=chi2, covariance_prior_units=covariance.tolist(),
                           columns=[".".join(axis) for axis in self.axes],
                           near_bounds=[".".join(self.axes[i]) for i in np.flatnonzero(abs(x) > 2.48)])
        return x, uncertainty, diagnostics


def fit(folder, team=TEAM, *, progress=None, stop=None, db=None):
    folder = Path(folder)
    if not team.strip():
        raise ValueError("A non-empty team name is required.")
    t0 = perf_counter()
    _check_stop(stop)
    if progress:
        progress(0, len(COMPONENTS) + 1, "L1 measuring camera responses")
    meta, measured, pairs = read_run(folder, stop=stop)
    problem = Inverse(meta, pairs, progress=progress, stop=stop)
    x, u, diagnostics = problem.solve(db=db)
    params = problem.unpack(x)
    estimates = {n: {} for n in COMPONENTS}
    labels = {}
    for i, (name, key) in enumerate(problem.axes):
        estimates[name][key] = [params[name][key], float(u[i] * problem.scale[i])]
        labels[f"{name}.{key}"] = "well" if u[i] < .1 else "coarse" if u[i] < .5 else "not"
    submission = dict(team=team, level="L1", seed=meta["seed"], acquisitions=meta["acquisitions"],
                      estimates=estimates, identifiability=labels)
    comparisons = []
    for row in pairs:
        _check_stop(stop)
        prediction = problem.model.predict(row.commands, params)
        nominal = problem.model.predict(row.commands, problem.unpack(np.zeros_like(x)))
        comparisons.append(dict(group=row.group, mode=row.mode, lenses=row.commands.lenses,
                                xy_um=row.xy.tolist(), predicted_um=prediction.tolist(), nominal_um=nominal.tolist(),
                                sigma_um=row.sigma.tolist(), even_um=row.even.tolist(),
                                residual_um=float(np.linalg.norm(row.xy - prediction)),
                                nominal_residual_um=float(np.linalg.norm(row.xy - nominal))))
    holdout = [r for r in comparisons if r["group"] == "holdout"]
    diagnostics.update(frames=measured, comparisons=comparisons, predictions=problem.model.calls,
                       seconds=perf_counter() - t0)
    _check_stop(stop)
    write_json(folder / "diagnostics.json", diagnostics)
    write_json(folder / "submission.json", submission)
    if progress:
        progress(len(COMPONENTS) + 1, len(COMPONENTS) + 1, "L1 fit and validation complete")
    chi2 = diagnostics["reduced_chi2"]
    chi2_text = "unavailable" if chi2 is None else f"{chi2:.2f}"
    print(f"L1 seed {meta['seed']} | {meta['acquisitions']} shots | {diagnostics['rank']}/18 rank | "
          f"reduced chi-square {chi2_text} | {diagnostics['seconds']:.1f} s offline")
    for row in holdout:
        print(f"Holdout {row['mode']} error in um, nominal {row['nominal_residual_um']:.3f}, "
              f"fitted {row['residual_um']:.3f}")
    print(folder / "submission.json")
    return submission


def main():
    from titan_app.solvers.l1_review import build

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    run = modes.add_parser("run", help="Collect the L1 protocol and fit it.")
    run.add_argument("--seed", type=int, required=True)
    run.add_argument("--budget", type=int, help="Optional maximum total acquisitions for this session.")
    run.add_argument("--team", default=TEAM)
    replay = modes.add_parser("fit", help="Refit an existing L1 archive without any new shots.")
    replay.add_argument("folder", type=Path)
    replay.add_argument("--team", default=TEAM)
    for mode in (run, replay):
        mode.add_argument("--physics-only", action="store_true", help="Start all fits at nominal instead of using ML.")
    args = parser.parse_args()
    if not args.team.strip():
        parser.error("Supply a non-empty team name.")
    with threadpool_limits(limits=1, user_api="blas"):
        if not args.physics_only:
            from titan_app.solvers.solver_api import open_database
        folder = collect(args.seed, args.budget) if args.action == "run" else args.folder
        if json.loads((folder / "experiment.json").read_bytes()).get("no_fit"):
            if args.action == "fit":
                print("No usable L1 calibration pairs. Estimates unchanged.")
            return
        with (nullcontext() if args.physics_only else open_database()) as db:
            fit(folder, args.team, db=db)
        print(build(folder))


if __name__ == "__main__":
    main()
