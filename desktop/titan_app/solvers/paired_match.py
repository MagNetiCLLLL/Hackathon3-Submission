"""L3 coordinate search with independent, paired Free Control replays.

The selection, repeat and check streams are local. Only the raw pixel SSE in
the recorded detector coordinates enters a decision. No practice data needed.
"""
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

import numpy as np

from titan_app.solvers.forward_match import (
    _Search, _bounds, _changes, _modes, _target_shot, distance, signature,
)
from titan_app.solvers.paired_views import find_pairs


@dataclass(frozen=True)
class Probe:
    lens: str
    field: str
    step: float
    fit: tuple[int, int]
    check: tuple[int, int]
    width_step: float = 0.


def _width_step(diag, name, axes, steps):
    """Bound a same-lens gain/width fallback by the measured correlation."""
    keys = diag.get("optical_columns", [])
    fields = (name + ".gain", name + ".half_width_mm")
    if not all(f in keys for f in fields):
        return 0.
    i, j = (keys.index(f) for f in fields)
    cov = diag["optical_covariance_prior_units"]
    variance = cov[i][i] * cov[j][j]
    if variance <= 0.:
        return 0.
    corr = cov[i][j] / variance**.5
    if corr > -.90:
        return 0.
    return float(max(-1., corr) * steps[axes.index((name, "half_width_mm"))])


def _configurations(meta, diag, name, pairs):
    """Reserve one isolated excitation. Prefer a focused pupil for the fit."""
    def isolated(pair):
        powers = meta["frames"][pair[0] - 1]["commands"]["lenses"]
        return sum(bool(v) for v in powers.values()) == 1

    def focus(pair):
        values = [diag["frames"][i - 1].get("radius_um") for i in pair]
        if any(not r or not isfinite(r) or r < 0 for r in values):
            return float("inf")
        return max(values)

    # A second, genuinely different setting is required. Two frames with
    # the steering sign flipped alone are not a change of lens excitation.
    for check in pairs:
        if not isolated(check):
            continue
        power = meta["frames"][check[0] - 1]["commands"]["lenses"][name]
        train = [p for p in pairs if not set(p).intersection(check)
                 and meta["frames"][p[0] - 1]["commands"]["lenses"][name] != power]
        if train:
            return min(train, key=focus), check
    return None


def plan(meta, diag, estimates, commands, rounds, *, one_sided=False):
    """One physical coordinate per round. Keep the fitted uncertainty caps."""
    views = find_pairs(meta, diag)
    if not views or not rounds:
        return []
    axes, center, low, high, cap, _ = _modes(meta, diag, estimates, commands, set(views))
    prior, _, _ = _bounds(meta, axes)
    room = np.minimum(center - low, high - center)
    if one_sided:
        # The multiscale grid discards individual out-of-range points. A
        # coordinate at a bound can still be explored in the other direction.
        room = np.where(room >= 0., np.maximum(center - low, high - center), room)
    steps = np.minimum(.7 * cap, room)
    configs = {n: _configurations(meta, diag, n, pairs) for n, pairs in views.items()}
    # Start with the least constrained imaging-lens position. Subsequently
    # rotate through lenses in prior-scaled uncertainty order, one at a time.
    eligible = [i for i, (name, _) in enumerate(axes) if configs.get(name) and steps[i] > 0]
    order = sorted(eligible, key=lambda i: (-steps[i] / prior[i], axes[i]))
    imaging = {"diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2"}
    first = next((i for i in order if axes[i][0] in imaging and axes[i][1] == "z_mm"), None)
    if first is not None:
        order.remove(first)
        order.insert(0, first)
    result, visited, fit_ids, check_ids = [], set(), set(), set()
    while order and len(result) < rounds:
        i = next((i for i in order if axes[i][0] not in visited), None)
        if i is None:
            visited.clear()
            continue
        order.remove(i)
        name, field = axes[i]
        fit, check = configs[name]
        if fit_ids.intersection(check) or check_ids.intersection(fit):
            continue
        visited.add(name)
        fit_ids.update(fit)
        check_ids.update(check)
        width = 0.
        if field == "gain" and not any(p.lens == name and p.field == "half_width_mm" for p in result):
            width = _width_step(diag, name, axes, steps)
        result.append(Probe(name, field, float(steps[i]), fit, check, width))
    return result


def _summary(deltas):
    """Raw SSE differences, paired by the local noise draw."""
    d = np.array(deltas, dtype=float)
    return dict(mean=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))),
                improved=int((d < 0).sum()), n=len(d))


def evidence(before, after):
    delta = np.subtract(after, before)
    return dict(before=before, after=after, views=[_summary(row) for row in delta],
                combined=_summary(delta.sum(axis=0)))


def _worse(row):
    return row["mean"] > 2 * row["se"]


def _supports(row):
    return row["mean"] < -row["se"] and row["improved"] > row["n"] / 2


def _conflict(repeat, independent, display):
    """Resolve a strong improvement contradicted by an imprecise measurement once."""
    tests = (repeat, independent, display)
    rows = [test["combined"] for test in tests]
    if not any(_supports(r) and r["mean"] < -2 * r["se"] for r in rows):
        return False
    branches = rows + [v for test in tests for v in test["views"]]
    if any(v["mean"] > 4 * v["se"] for v in branches):
        return False
    return any(r["mean"] >= 0 for r in rows) or any(_worse(v) for v in branches)


def decide(repeat, independent, display, *, coupled=False):
    """Never let a large, noisy Load loss outweigh contrary scan evidence."""
    for label, test in (("repeat", repeat), ("check", independent), ("display", display)):
        if _worse(test["combined"]) or any(_worse(v) for v in test["views"]):
            return False, f"Regression on {label}."
    a, b, c = (t["combined"] for t in (repeat, independent, display))
    # A second degree of freedom can compensate the first at the search
    # excitation. Require independent evidence at the other excitation.
    if coupled and not _supports(b):
        return False, "Joint gain/width change lacks independent scan support."
    # The screen that selected the sign cannot by itself approve an update.
    # At least one of the two scan configurations must improve on new noise.
    if min(a["mean"], b["mean"]) >= 0:
        return False, "Neither scan pair improved."
    if sum(t["mean"] < 0 for t in (a, b, c)) < 2 or not any(_supports(t) for t in (a, b, c)):
        return False, "Insufficient repeatable support."
    return True, "Confirmed by independent paired replays."


class PairedSearch(_Search):
    method = "paired"

    def _batch(self, estimates, indices, seeds):
        values = []
        for i in indices:
            row = []
            for seed in seeds:
                loss = distance(self.targets[i], self.simulate(estimates, i, seed)[1])
                if loss is None:
                    return None
                row.append(loss)
            values.append(row)
        return values

    def _compare(self, current, proposed, indices, seeds):
        before = self._batch(current, indices, seeds)
        after = self._batch(proposed, indices, seeds) if before is not None else None
        if after is None:
            return None
        return evidence(before, after)

    def _screen(self, current, probe, row, before, width_step=0.):
        trials = []
        for sign in (1, -1):
            for fraction in (1., .5):
                delta = sign * fraction * probe.step
                proposed = deepcopy(current)
                proposed[probe.lens][probe.field][0] += delta
                trial = dict(round=self.round, delta=delta, parameter=row["parameter"])
                if width_step:
                    trial["width_delta"] = sign * fraction * width_step
                    proposed[probe.lens]["half_width_mm"][0] += trial["width_delta"]
                self.trace["trials"].append(trial)
                self.trace["attempted"] += 1
                after = self._batch(proposed, probe.fit, row["local_streams"]["screen"])
                if after is None:
                    trial["rejected"] = "Empty probe."
                    continue
                test = trial["screen"] = evidence(before, after)
                if test["combined"]["mean"] >= 0 or any(_worse(v) for v in test["views"]):
                    trial["rejected"] = "No consistent decrease across the two approaches."
                else:
                    trials.append((test["combined"]["mean"], proposed, trial))
                break
        return trials

    def _streams(self):
        # Assign streams by phase and round, never by the challenge identity.
        base = 41000000 + self.round * 100000
        return {label: [base + 1000*j for j in range(offset, offset+n)]
                for label, offset, n in (("screen", 0, 3), ("repeat", 10, 4),
                                         ("check", 20, 4), ("display", 30, 8))}

    def _step(self, current, probe, row):
        streams = row["local_streams"] = self._streams()
        before = self._batch(current, probe.fit, streams["screen"])
        if before is None:
            row["reason"] = "Empty local baseline."
            return None
        trials = self._screen(current, probe, row, before)
        if not trials and probe.width_step:
            trials = self._screen(current, probe, row, before, probe.width_step)
        if not trials:
            row["reason"] = "No supported direction on the scan pair."
            return None
        _, proposed, trial = min(trials, key=lambda t: t[0])
        for _, _, other in trials:
            if other is not trial:
                other["rejected"] = "Higher paired search loss."
        return self._confirm(current, proposed, probe, row, trial)

    def _confirm(self, current, proposed, probe, row, trial):
        """Validate a single frozen candidate on fresh streams, independent of the screen."""
        streams = row["local_streams"]
        for label, indices in (("repeat", probe.fit), ("check", probe.check), ("display", [0])):
            test = self._compare(current, proposed, indices, streams[label])
            if test is None:
                row["reason"] = trial["rejected"] = "Empty validation replay."
                return None
            trial[label] = test
        if _conflict(trial["repeat"], trial["check"], trial["display"]):
            # Prespecified single extension. Keep every original sample.
            # Offsets 10..19 and 20..29 keep training/check draws disjoint.
            for label, indices in (("repeat", probe.fit), ("check", probe.check)):
                more = [streams[label][-1] + 1000*j for j in range(1, 7)]
                extra = self._compare(current, proposed, indices, more)
                if extra is None:
                    row["reason"] = trial["rejected"] = "Empty extended validation replay."
                    return None
                streams[label].extend(more)
                trial[label] = evidence(*[np.concatenate((trial[label][k], extra[k]), axis=1).tolist()
                                          for k in ("before", "after")])
        accepted, row["reason"] = decide(trial["repeat"], trial["check"], trial["display"],
                                         coupled="width_delta" in trial)
        if not accepted:
            trial["rejected"] = row["reason"]
            return None
        # This is the deterministic display replay, not a selection sample.
        frame, vector = self.simulate(proposed)
        loss = distance(self.targets[0], vector)
        if loss is None:
            row["reason"] = trial["rejected"] = "Empty display replay."
            return None
        row.update(accepted=True, delta=trial["delta"], changes=_changes(current, proposed))
        return proposed, frame, loss

    def run(self, start, rounds):
        info = self.trace
        first, base = self.simulate(start)
        if first is None:
            raise ValueError("Free Control could not render the initial reference.")
        loss = distance(self.targets[0], base)
        info.update(method=self.method, requested_rounds=rounds, loss_before=loss, loss_after=loss,
                    reason=f"{self.method.capitalize()} refinement disabled." if not rounds else "No usable reference.")
        if not rounds or loss is None:
            return start, first
        probes = plan(self.meta, self.diag, start, self.reference.commands, rounds,
                      one_sided=self.method == "multiscale")
        if not probes:
            info["reason"] = "No distinct opposite-approach configurations. Kept first fit."
            return start, first
        fit = info["fit_indices"] = list(dict.fromkeys(i for p in probes for i in p.fit))
        check = info["validation_indices"] = list(dict.fromkeys(i for p in probes for i in p.check))
        for i in fit + check:
            self.check()
            self.targets[i] = signature(_target_shot(self.folder, self.meta, i)["image"])
        original = self.measure(start, fit)
        current, image = start, first
        for self.round, probe in enumerate(probes, 1):
            row = dict(round=self.round, parameter=f"{probe.lens}.{probe.field}", step=probe.step,
                       fit_indices=list(probe.fit), validation_indices=list(probe.check), accepted=False)
            info["rounds"].append(row)
            if current[probe.lens][probe.field][0] != start[probe.lens][probe.field][0]:
                row["reason"] = "Already updated with this lens gain."
                continue
            if any(self.targets[i] is None for i in probe.fit + probe.check):
                row["reason"] = "Empty recorded view."
                continue
            result = self._step(current, probe, row)
            if result is not None:
                current, image, info["loss_after"] = result
                self.confirmed(current)
                info["accepted"] += 1
        info["changes"] = _changes(start, current)
        # A fixed single-draw readout keeps the original viewer comparable.
        # Acceptance uses the independent batches recorded in trials instead.
        final = self.measure(current, fit) if current is not start else original
        if original is not None and final is not None:
            info.update(losses_before=[loss, *original], losses_after=[info["loss_after"], *final],
                        objective_before=loss + sum(original), objective_after=info["loss_after"] + sum(final))
        info["reason"] = (f"{self.method.capitalize()} L3 accepted {info['accepted']} of {len(probes)} rounds. "
                          "Display SSE is a single replay. Decisions use separate repeated comparisons.")
        return current, image
