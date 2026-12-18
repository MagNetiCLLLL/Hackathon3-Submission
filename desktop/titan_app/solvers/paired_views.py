"""Select archived opposite-approach views without consulting images or fit residuals."""

from collections import defaultdict
from math import isfinite
from statistics import median

from titan_app.solvers.forward_render import frame_settings


def find_pairs(meta, diag) -> dict[str, list[tuple[int, int]]]:
    """Return one-based (increasing, decreasing) frame indices per powered lens.

    Steering sign and lens approach are distinct. Reconstruct the latter from
    the full archive, including intervening rejected frames and session breaks.
    A multi-lens pair may occur under several lenses and is a joint observation.
    """
    settings = defaultdict(dict)
    for i, (record, measured) in enumerate(zip(meta["frames"], diag["frames"], strict=True), 1):
        counts = measured.get("counts")
        if (record["group"] in ("baseline", "holdout", "c2_refine") or record["commands"]["specimen"]
                or measured.get("rejected") or not counts or not isfinite(counts) or counts <= 0):
            continue
        cmd, directions = frame_settings(meta, i)
        lenses = tuple(sorted(cmd.lenses.items()))
        coils = tuple(sorted(cmd.deflectors.items()))
        key = lenses, coils, cmd.ht_volts, cmd.exposure_ms, cmd.binning
        # Repeated shots at identical settings do not supply a new configuration.
        branch = tuple(directions[n] for n, power in lenses if power)
        settings[key].setdefault(branch, i)

    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for (lenses, coils, *_), shots in settings.items():
        active = [(name, power) for name, power in lenses if power]
        steering = sum(any(xy) for _, xy in coils)
        for j, (name, power) in enumerate(active):
            # Prefer pairs where only the lens of interest changed branch.
            matches = [(sum(a != b for a, b in zip(up, down)), i, k)
                       for up, i in shots.items() if up[j] == 1
                       for down, k in shots.items() if down[j] == -1]
            if matches:
                changed, i, k = min(matches)
                priority = len(active), changed, not steering, steering
                groups[name][priority][power].append((i, k))

    result = {}
    for name, tiers in sorted(groups.items()):
        pairs = []
        for _, by_power in sorted(tiers.items()):
            # Lens scales differ. Start at the middle of the available powers
            # and cover each once before revisiting one with different steering.
            middle = median(by_power)
            order = sorted(by_power, key=lambda p: (abs(p - middle), p))
            for j in range(max(map(len, by_power.values()))):
                pairs.extend(by_power[p][j] for p in order if j < len(by_power[p]))
        result[name] = pairs
    return result
