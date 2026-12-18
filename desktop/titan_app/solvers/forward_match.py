"""Jointly match the displayed image and saved calibration views in Free Control.

All perturbations change physical estimates only. The archive fixes the
camera commands for each comparison. This module has no challenge session.
"""

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, vstack

from titan_app.solvers import validate_match_method
from titan_app.solvers.forward_render import ForwardRenderer
from titan_app.free_preview import SolutionPreview, publish_frame
from titan_app.imaging.image_reduction import load_crop
from titan_app.resources import CPU_BUDGET, LIMIT, wait_for_capacity
from titan_app.solvers.l1_protocol import write_json
from titan_app.solvers.l1_review import validate_archive
from titan_app.titan import MissingImageError

# Common random numbers compare competing local models. None of these
# constants use the challenge seed or its acquisition index.
DISPLAY_SEED = 726103
CHECK_SEED = 753017
MODES = 6
FIT_VIEWS = 4
CHECK_VIEWS = 2


def signature(image):
    """Raw counts at native detector coordinates, stored sparsely for 4K frames."""
    if image.ndim != 2 or image.shape[0] != image.shape[1]:
        raise ValueError("Expected a square detector image.")
    flat = image.ravel()
    pixels = np.flatnonzero(flat)
    if not pixels.size:
        return None
    values = flat[pixels].astype(np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        return None
    return csr_matrix((values, pixels, [0, len(pixels)]), shape=(1, flat.size))


def distance(target, predicted):
    """Sum of squared pixel differences. Cast before subtraction to avoid uint32 wrap."""
    if target is None or predicted is None:
        return None
    if target.shape != predicted.shape:
        raise ValueError("Incompatible detector sizes.")
    delta = (target - predicted).data
    return float(delta @ delta)


def _active(name, commands):
    if name in commands.lenses:
        return bool(commands.lenses[name])
    if name in commands.deflectors:
        return any(commands.deflectors[name])
    return name == "c2_aperture"


def _bounds(meta, axes):
    from mlm3.column_oracle.score import prior_sigma

    scale, low, high = [], [], []
    for name, key in axes:
        nominal = meta["nominal"][name]
        s = prior_sigma(key, nominal)
        scale.append(s)
        if key == "hysteresis":
            lo, hi = .0005, .005
        else:
            lo, hi = nominal[key] - 2.5 * s, nominal[key] + 2.5 * s
        low.append(lo)
        high.append(hi)
    return np.array(scale), np.array(low), np.array(high)


def _modes(meta, diag, estimates, commands, scan_components=()):
    """Scale the fitted covariance to physical units before selecting coupled changes."""
    axes = [(n, k) for n, group in estimates.items() for k in group]
    scale, lower, upper = _bounds(meta, axes)
    initial = np.array([estimates[n][k][0] for n, k in axes])
    reported = np.array([estimates[n][k][1] for n, k in axes])
    if not (np.all(np.isfinite(initial)) and np.all(np.isfinite(reported)) and np.all(reported > 0)):
        raise ValueError("Invalid physical estimate or uncertainty.")
    covariance = np.zeros((len(axes), len(axes)))
    groups = [(diag.get("optical_columns", diag.get("columns")),
               diag.get("optical_covariance_prior_units", diag.get("covariance_prior_units")), False)]
    if diag.get("upstream"):
        upstream = diag["upstream"]
        revised = diag.get("c2_refinement", {})
        updated = bool(revised.get("accepted"))
        groups.append((upstream["columns"], revised["covariance"] if updated else
                       upstream["covariance_prior_units"], updated))
    for names, matrix, physical in groups:
        ids = [axes.index(tuple(name.split("."))) for name in names]
        block = np.asarray(matrix, dtype=float)
        if block.shape != (len(ids), len(ids)) or not np.all(np.isfinite(block)):
            raise ValueError("Invalid covariance for forward matching.")
        if not physical:
            block = block * np.outer(scale[ids], scale[ids])
        covariance[np.ix_(ids, ids)] = block
    # Inactive components have no local image derivative. Previously refined
    # gun parameters do not share the covariance of the pre-refinement fit.
    mask = np.array([(_active(n, commands) or n in scan_components)
                     and not (n == "gun_deflector" and diag.get("gun_refinement"))
                     for n, _ in axes])
    covariance[~mask, :] = 0.
    covariance[:, ~mask] = 0.
    sd = np.sqrt(np.maximum(0., np.diag(covariance)))
    # Preserve correlations. Limit moves by both optical and reported errors.
    cap = np.minimum(reported, sd)
    factor = np.divide(cap, sd, out=np.zeros_like(sd), where=sd > 0.) / scale
    scaled = covariance * np.outer(factor, factor)
    eig, basis = np.linalg.eigh((scaled + scaled.T) / 2)
    directions = []
    for j in np.argsort(eig)[::-1][:MODES]:
        if eig[j] < 1.e-16:
            break
        step = basis[:, j] * np.sqrt(eig[j]) * scale
        # Deterministic sign across eigensolver implementations.
        if step[np.argmax(np.abs(step))] < 0:
            step *= -1
        step[~mask] = 0.
        directions.append(step)
    return axes, initial, lower, upper, cap, directions


def _scan_views(meta, diag):
    """Retain both approach directions for each set of energized components."""
    views = {}
    for i, (r, measured) in enumerate(zip(meta["frames"], diag["frames"], strict=True), 1):
        if (r["group"] in ("baseline", "holdout", "c2_refine") or r["sign"] < 0
                or r["commands"]["specimen"] or measured.get("rejected") or not measured.get("counts")):
            continue
        cmd = r["commands"]
        active = {n for n, v in cmd["lenses"].items() if v}
        active.update(n for n, xy in cmd["deflectors"].items() if any(xy))
        if active:
            views.setdefault(frozenset(active), {}).setdefault(r.get("branch", 0), i)
    return views


def _split_views(views, axes, cap, modes):
    """Prefer diverse energized elements affected by the fitted uncertainty modes."""
    weights = {}
    for j, (name, _) in enumerate(axes):
        if cap[j] > 0:
            weight = max(abs(step[j]) for step in modes) / cap[j]
            weights[name] = max(weights.get(name, 0.), float(weight))

    def relevance(active):
        return sum(weights.get(n, 0.) for n in sorted(active))

    pool = [a for a in views if relevance(a) > 0. or weights.get("c2_aperture")]
    selected, covered = [], set()
    while pool and len(selected) < FIT_VIEWS + CHECK_VIEWS:
        active = max(pool, key=lambda a: (relevance(a - covered), relevance(a)))
        pool.remove(active)
        # Positive approaches are recorded first. Alternate where possible so
        # both the fit and the confirmation exercise L3 hysteresis.
        branches = views[active]
        preferred = -1 if len(selected) % 2 else 1
        selected.append(branches.get(preferred, next(iter(branches.values()))))
        covered.update(active)
    return selected[:-CHECK_VIEWS], selected[-CHECK_VIEWS:]


def _target_shot(folder, meta, index):
    record = meta["frames"][index - 1]
    crop, (y, x), shape = load_crop(folder, record, index)
    image = np.zeros(tuple(shape), dtype=np.uint32)
    image[y:y+crop.shape[0], x:x+crop.shape[1]] = crop
    commands = record["commands"]
    return dict(record, image=image, exposure_s=commands["exposure_ms"] / 1000, binning=commands["binning"])


def _proposal(gram, rhs):
    """Regularized local least squares in principal standard-deviation units."""
    reg = max(1.e-10, float(np.max(np.diag(gram))) * .005)
    x = np.linalg.solve(gram + np.eye(len(gram)) * reg, rhs)
    return x / max(1., np.linalg.norm(x))


def _changes(initial, estimates):
    changes = {}
    for name, fields in initial.items():
        for key, (old, sigma) in fields.items():
            new = estimates[name][key][0]
            if new != old:
                changes[f"{name}.{key}"] = dict(before=old, after=new, step_in_sigma=(new-old)/sigma)
    return changes


class _Search:
    """Index zero is the displayed reference. All other indices are archive positions."""

    checkpoint = None

    def confirmed(self, current):
        if self.checkpoint is not None:
            self.checkpoint(current, stage=f"Confirmed Free Control round {self.round}")

    def __init__(self, folder, meta, diag, reference, directions, render, progress, stop, on_preview):
        self.folder, self.meta, self.diag = folder, meta, diag
        self.reference, self.directions = reference, directions
        self.render, self.progress, self.stop = render, progress, stop
        self.on_preview = on_preview
        self.targets = {0: signature(reference.shot["image"])}
        self.trace = dict(version=2, metric="raw_sse", simulations=0, attempted=0, accepted=0,
                          noise_policy="independent", reference_count=reference.count,
                          noise_seed=DISPLAY_SEED, check_seed=CHECK_SEED,
                          trials=[], checks=[], changes={}, rounds=[],
                          fit_indices=[], validation_indices=[], acquisitions=meta["acquisitions"],
                          resource_limits=dict(system_percent=LIMIT, logical_cpus=CPU_BUDGET))
        self.round = 0

    def check(self):
        if self.stop and self.stop.is_set():
            raise InterruptedError("Stopped during full-model matching.")

    def simulate(self, estimates, index=0, seed=DISPLAY_SEED):
        self.check()
        # Allow for the native detector and reference, pixel processing and transfer maps.
        wait_for_capacity(self.stop, self.progress, reserve=512 * 1024**2)
        info = self.trace
        seed += index
        if self.progress:
            label = f"shot #{self.meta['frames'][index-1]['count']}" if index else "reference"
            self.progress(0, 0, f"Free Control / round {self.round} / {label} / simulation {info['simulations'] + 1}")
        self.check()
        info["simulations"] += 1
        try:
            if index:
                frame = self.render.render(index, estimates, seed)
            else:
                frame = self.render.render_commands(self.reference.commands, self.directions, estimates, seed)
        except MissingImageError:
            return None, None
        except ValueError as exc:
            if str(exc) != "zero-size array to reduction operation maximum which has no identity":
                raise
            return None, None
        self.check()
        if frame is None or frame.shot.get("image") is None or not frame.shot["image"].size:
            return None, None
        if self.on_preview is not None:
            target = _target_shot(self.folder, self.meta, index) if index else self.reference.shot
            reference = (target["count"] if index else self.reference.count), target
            publish_frame(self.on_preview, frame, count=info["simulations"], reference=reference,
                          estimates=estimates, noise_seed=seed)
        return frame, signature(frame.shot["image"])

    def measure(self, estimates, indices, seed=DISPLAY_SEED):
        losses = []
        for i in indices:
            _, vector = self.simulate(estimates, i, seed)
            loss = distance(self.targets[i], vector)
            if loss is None:
                return None
            losses.append(loss)
        return losses

    def objective(self, losses):
        return float(sum(losses)) if losses is not None else None

    def scan_stable(self, before, after):
        """Do not trade a large aggregate scan regression for a better display."""
        return sum(after[1:]) <= sum(before[1:]) * 1.04

    def confirm(self, current, proposal, trial):
        """Retest the joint fit with new local noise and two unused views."""
        if self.repeat is None:
            self.repeat = self.measure(current, self.fit, CHECK_SEED)
        before = self.objective(self.repeat)
        repeated = self.measure(proposal, self.fit, CHECK_SEED)
        after = self.objective(repeated)
        trial["independent_noise"] = dict(before=before, after=after, losses_before=self.repeat, losses_after=repeated)
        if (before is None or after is None or after >= before * .998
                or repeated[0] > self.repeat[0] * 1.002 or not self.scan_stable(self.repeat, repeated)):
            return "Improvement did not repeat with independent noise."
        for index in self.trace["validation_indices"]:
            if index not in self.validation:
                _, vector = self.simulate(current, index, CHECK_SEED)
                self.validation[index] = distance(self.targets[index], vector)
            before = self.validation[index]
            _, vector = self.simulate(proposal, index, CHECK_SEED)
            after = distance(self.targets[index], vector)
            self.trace["checks"].append(dict(round=self.round, mode=trial["mode"], index=index,
                                             before=before, after=after))
            if before is None or after is None:
                return "A validation frame was empty."
            # Many small accepted moves must not accumulate a large regression.
            initial = self.first_checks.setdefault(index, before)
            if after > min(before, initial) * 1.04:
                return "Another optical configuration gave a worse image match."
        return None

    def step(self, current, before, radius):
        """Accumulate a small normal matrix one detector at a time, even for 4K archives."""
        info = self.trace
        x = np.array([current[n][k][0] for n, k in self.axes])

        def move(delta):
            candidate = deepcopy(current)
            for (n, k), v in zip(self.axes, np.clip(x + delta, self.low, self.high), strict=True):
                candidate[n][k][0] = float(v)
            return candidate

        def record(label, losses, delta):
            trial = dict(round=self.round, mode=label, loss=losses[0] if losses else None,
                         losses=losses, objective=self.objective(losses))
            info["attempted"] += 1
            info["trials"].append(trial)
            if (losses is not None and losses[0] <= before[0] and trial["objective"] < old * .995
                    and self.scan_stable(before, losses) and self.scan_stable(info["losses_before"], losses)):
                improvements.append((trial, delta))

        old = self.objective(before)
        row = dict(round=self.round, radius=radius, before=old, accepted=False)
        info["rounds"].append(row)
        improvements = []
        # Symmetric probes never cross the physical ranges or the initial trust region.
        room = np.maximum(0., np.minimum(self.high - x, x - self.low))
        steps = [np.clip(radius * mode, -room, room) for mode in self.modes]
        steps = [s for s in steps if np.any(s)]
        if not steps:
            row["reason"] = "No feasible local direction."
            return None
        gram = np.zeros((len(steps), len(steps)))
        rhs = np.zeros(len(steps))
        plus, minus = [[] for _ in steps], [[] for _ in steps]
        valid = np.ones(len(steps), dtype=bool)
        for i in self.fit:
            target = self.targets[i]
            rows = [csr_matrix(target.shape, dtype=np.float64)] * len(steps)
            for j, delta in enumerate(steps):
                if not valid[j]:
                    continue
                _, a = self.simulate(move(delta), i)
                _, b = self.simulate(move(-delta), i)
                if a is None or b is None:
                    valid[j] = False
                    continue
                plus[j].append(distance(target, a))
                minus[j].append(distance(target, b))
                rows[j] = (a - b) * .5
            jac = vstack(rows, format="csr")
            gram += (jac @ jac.T).toarray()
            rhs += (jac @ (target - self.baseline[i]).T).toarray().ravel()
        for j, delta in enumerate(steps):
            record(f"+{j+1}", plus[j] if valid[j] else None, delta)
            record(f"-{j+1}", minus[j] if valid[j] else None, -delta)
        if valid.any():
            delta = np.array(steps)[valid].T @ _proposal(gram[np.ix_(valid, valid)], rhs[valid])
            if np.any(delta):
                for label, factor in (("joint", 1.), ("damped", .4)):
                    record(label, self.measure(move(factor * delta), self.fit), factor * delta)

        row["reason"] = "No reliable joint improvement." if valid.any() else "Empty local probes."
        # A good reference alone is insufficient. Try a runner-up when confirmation fails.
        for trial, delta in sorted(improvements, key=lambda item: item[0]["objective"])[:3]:
            proposed = move(delta)
            reason = self.confirm(current, proposed, trial)
            if reason:
                row["reason"] = trial["rejected"] = reason
                continue
            # A probe image may have been discarded to keep memory bounded. Do
            # not replace the last good result until its replay is also usable.
            image, vector = self.simulate(proposed)
            if vector is None:
                row["reason"] = trial["rejected"] = "Empty local reference replay."
                continue
            baseline = {0: vector}
            if self.round < info["requested_rounds"]:
                for i in self.fit[1:]:
                    _, baseline[i] = self.simulate(proposed, i)
                if any(v is None for v in baseline.values()):
                    row["reason"] = trial["rejected"] = "Empty local scan replay."
                    continue
            self.baseline = baseline
            row.update(accepted=True, mode=trial["mode"], after=trial["objective"],
                       changes=_changes(current, proposed),
                       reason="Confirmed with independent noise and two other scan settings.")
            return proposed, trial["losses"], image
        return None

    def run(self, start, rounds):
        info = self.trace
        first, base = self.simulate(start)
        if first is None:
            raise ValueError("Free Control could not render the initial reference.")
        loss = distance(self.targets[0], base)
        info.update(loss_before=loss, loss_after=loss, requested_rounds=rounds)
        if not rounds or loss is None:
            info["reason"] = "Local rounds disabled." if not rounds else "No usable image contrast."
            return start, first

        views = _scan_views(self.meta, self.diag)
        axes, x, low, high, cap, modes = _modes(self.meta, self.diag, start, self.reference.commands,
                                                set().union(*views))
        if not modes:
            info["reason"] = "No active physical directions."
            return start, first
        train, checks = _split_views(views, axes, cap, modes)
        if len(checks) < CHECK_VIEWS:
            info["reason"] = "Too few independent scan configurations."
            return start, first
        info.update(fit_indices=train, validation_indices=checks)
        self.fit = [0, *train]
        self.axes, self.modes = axes, modes
        self.low, self.high = np.maximum(low, x - .8 * cap), np.minimum(high, x + .8 * cap)
        self.baseline = {0: base}
        losses = [loss]
        for i in train + checks:
            self.check()
            self.targets[i] = signature(_target_shot(self.folder, self.meta, i)["image"])
            if i in train:
                _, self.baseline[i] = self.simulate(start, i)
                losses.append(distance(self.targets[i], self.baseline[i]))
        if None in losses or any(self.targets[i] is None for i in checks):
            info["reason"] = "An initial matched view was empty."
            return start, first
        # Every detector count has the same scale throughout the finite differences and fit.
        info.update(losses_before=losses, losses_after=losses,
                    objective_before=self.objective(losses), objective_after=self.objective(losses))
        current, image = start, first
        radius, failures = .4, 0
        self.repeat, self.validation, self.first_checks = None, {}, {}
        for self.round in range(1, rounds + 1):
            if info["objective_after"] < 1.e-7:
                info["reason"] = "Images already match."
                return current, image
            accepted = self.step(current, losses, radius)
            if accepted is None:
                failures += 1
                radius *= .5
                if failures >= 2:
                    break
                continue
            current, losses, image = accepted
            self.confirmed(current)
            info.update(accepted=info["accepted"] + 1, loss_after=losses[0], losses_after=losses,
                        objective_after=self.objective(losses), changes=_changes(start, current))
            failures, self.repeat, self.validation = 0, None, {}
            radius = max(.05, radius * .7)
        info["reason"] = info["rounds"][-1]["reason"]
        if info["accepted"] and not info["rounds"][-1]["accepted"]:
            info["reason"] = "Kept the last confirmed fit. " + info["reason"]
        return current, image


def refine(folder, submission, reference, directions, *, rounds=1, progress=None, stop=None, on_preview=None,
           method="baseline", checkpoint=None):
    """Run the final stage, preserving the first fit and binding the output pair to the final fit."""
    if type(rounds) is not int or not 0 <= rounds <= 100:
        raise ValueError("Expected 0 to 100 local rounds.")
    folder = Path(folder)
    meta = json.loads((folder / "experiment.json").read_bytes())
    validate_match_method(method, meta["level"])
    validate_archive(meta, submission)
    if (reference.level, reference.seed) != (meta["level"], meta["seed"]):
        raise ValueError("Reference belongs to a different session.")
    path = folder / "submission.json"
    original = path.read_bytes()
    if json.loads(original) != submission:
        raise ValueError("The submitted estimates changed before forward matching.")
    diag = json.loads((folder / "diagnostics.json").read_bytes())
    if stop and stop.is_set():
        raise InterruptedError("Matching cancelled.")
    if progress:
        progress(0, 0, "Preparing independent Free Control column")
    renderer = ForwardRenderer(meta)
    try:
        search_type = _Search
        if method == "paired":
            from titan_app.solvers.paired_match import PairedSearch
            search_type = PairedSearch
        elif method == "multiscale":
            from titan_app.solvers.multiscale_match import MultiscaleSearch
            search_type = MultiscaleSearch
        search = search_type(folder, meta, diag, reference, directions, renderer, progress, stop, on_preview)
        search.checkpoint = checkpoint
        estimates, image = search.run(submission["estimates"], rounds)
        search.check()
    finally:
        renderer.close()
    info = search.trace
    result = dict(submission, estimates=estimates)
    preview = SolutionPreview(reference, image, directions.copy(), info["noise_seed"], info["simulations"])
    pair_path = folder / "forward_pair.npz"
    np.savez_compressed(pair_path, reference=reference.shot["image"], simulation=image.shot["image"])
    info.update(pair_sha256=sha256(pair_path.read_bytes()).hexdigest(), commands=asdict(reference.commands),
                directions=directions, initial_sha256=sha256(original).hexdigest())
    (folder / "initial_submission.json").write_bytes(original)
    if estimates is not submission["estimates"]:
        write_json(path, result)
    info["submission_sha256"] = sha256(path.read_bytes()).hexdigest()
    write_json(folder / "forward_match.json", info)
    return result, preview, info
