"""Bounded coarse-to-fine L3 fitting in Free Control, using raw count SSE only."""

from copy import deepcopy

from titan_app.solvers import forward_match
from titan_app.solvers.paired_match import PairedSearch, _supports, _worse, evidence


# One tick is an eighth of the first half-range. Integer addresses let
# overlapping grids reuse the same draws, including empty local images.
_MAX_LEVELS = 3
_TICKS = 2 ** _MAX_LEVELS


def _improves(test):
    """Require a repeatable decrease and protect both magnetic approaches."""
    return _supports(test["combined"]) and not any(_worse(v) for v in test["views"])


def _select(losses, center, grid):
    """Use the coarser points first. A finer point must resolve their difference."""
    best = center
    for offsets in ((-2, 2), (-1, 1)):
        options = []
        for offset in offsets:
            q = grid[2 + offset]
            if losses.get(q) is None:
                continue
            # The proposal must improve over the original estimate as well
            # as the incumbent. Noise in an intermediate step must not drift.
            if not _improves(evidence(losses[0], losses[q])):
                continue
            delta = evidence(losses[best], losses[q])
            if _improves(delta):
                options.append((delta["combined"]["mean"], abs(q), q))
        if options:
            best = min(options)[2]
    return best


class MultiscaleSearch(PairedSearch):
    method = "multiscale"

    def _step(self, current, probe, row):
        streams = row["local_streams"] = self._streams()
        levels = row["levels"] = []
        original, sigma = current[probe.lens][probe.field]
        _, lower, upper = forward_match._bounds(self.meta, [(probe.lens, probe.field)])
        tick = probe.step / _TICKS
        limit = min(sigma, 2 * probe.step)
        row["max_displacement"] = limit

        def allowed(q):
            delta = q * tick
            return (abs(delta) <= limit and lower[0] <= original + delta <= upper[0]
                    and (not q or original + delta != original))

        def candidate(q):
            values = deepcopy(current)
            values[probe.lens][probe.field][0] = original + q * tick
            return values

        before = self._batch(current, probe.fit, streams["screen"])
        if before is None:
            row["reason"] = "Empty local baseline."
            return None

        losses, trials = {0: before}, {}
        center, spacing = 0, _TICKS // 2
        for level in range(1, _MAX_LEVELS + 1):
            self.check()
            grid = [center + k * spacing for k in range(-2, 3)]
            points = [q for q in grid if allowed(q)]
            state = dict(level=level, center=center * tick, spacing=spacing * tick,
                         offsets=[q * tick for q in points])
            levels.append(state)
            if self.progress:
                self.progress(0, 0, f"Free Control / {row['parameter']} / grid {level} / "
                              f"spacing {spacing * tick:.4g}")
            for q in points:
                if q in losses:
                    continue
                trial = trials[q] = dict(round=self.round, parameter=row["parameter"],
                                         level=level, delta=q * tick)
                self.trace["trials"].append(trial)
                self.trace["attempted"] += 1
                after = losses[q] = self._batch(candidate(q), probe.fit, streams["screen"])
                if after is None:
                    trial["rejected"] = "Empty local image."
                    continue
                screen = trial["screen"] = evidence(before, after)
                if any(_worse(v) for v in screen["views"]):
                    trial["rejected"] = "Regression on a lens approach."
                elif not _supports(screen["combined"]):
                    trial["rejected"] = "No repeatable decrease from the initial estimate."

            best = _select(losses, center, grid)
            state["best"] = best * tick
            shift = best - center
            center = best
            if level == _MAX_LEVELS:
                state["action"] = "Level limit reached."
                break
            if abs(shift) == 2 * spacing and allowed(center + shift // 2):
                state["action"] = "Move centre to the boundary."
                continue
            if not shift:
                # A resolved rise or an empty image can bracket a narrower
                # minimum. Flat or noise-dominated neighbours do not warrant
                # more sampling. Compare adjacent points, not distant tails.
                neighbors = [q for q in (center - spacing, center + spacing) if q in points]
                if neighbors and all(losses[q] is not None and not _worse(
                        evidence(losses[center], losses[q])["combined"]) for q in neighbors):
                    state["action"] = "Stop at the noise floor."
                    break
            spacing //= 2
            state["action"] = "Halve spacing around the best point."

        for q, trial in trials.items():
            if q != center:
                trial.setdefault("rejected", "Another grid point retained.")
        if not center:
            row["reason"] = "No supported move. " + levels[-1]["action"]
            return None
        # Only this candidate sees the fresh repeat, check and display draws.
        # No retry on the validation set. Preserve the last confirmed fit on failure.
        return self._confirm(current, candidate(center), probe, row, trials[center])
