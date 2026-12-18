"""Replay solver commands on an isolated copy of the GUI's Free Control column.

The GUI always constructs an L3 NominalModel. L1 and L2 estimates fill only
their own fields, with all other geometry nominal and hysteresis zero. Each
candidate defines its own initial beam-current reference. No challenge
session or practice data is used.
"""

from math import isfinite
from operator import index

from titan_app.free_model import FreeModel
from titan_app.titan import BINNINGS, LEVEL_COUNTS, Commands, Frame


def physical_values(estimates):
    """Flatten nested submission pairs or candidate scalars, never using sigma as a value."""
    values = {}
    for name, fields in estimates.items():
        for key, pair in fields.items():
            if isinstance(pair, (list, tuple)):
                if len(pair) != 2:
                    raise ValueError(f"Expected [value, sigma] for {name}.{key}.")
                pair = pair[0]
            value = float(pair)
            if not isfinite(value):
                raise ValueError(f"Nonfinite value for {name}.{key}.")
            values[name, key] = value
    return values


def frame_settings(meta, frame_index):
    """Return the commands and lens directions for a one-based archive index.

    Each new L3 image records its own pre-exposure approach. Older series
    only prepared a steering pair at its start or at a session boundary.
    """
    frames = meta["frames"]
    if isinstance(frame_index, bool) or not 1 <= index(frame_index) <= len(frames):
        raise IndexError("Frame index must be between 1 and the number of saved images.")
    i = index(frame_index) - 1
    raw = frames[i]["commands"]
    commands = Commands(**(raw | {
        "lenses": raw["lenses"].copy(),
        "deflectors": {name: tuple(xy) for name, xy in raw["deflectors"].items()},
    }))
    start = max((offset for offset in meta.get("session_offsets", []) if 0 <= offset <= i), default=0)
    previous = dict.fromkeys(commands.lenses, 1.)
    directions = dict.fromkeys(previous, 1)
    for k in range(start, i + 1):
        record = frames[k]
        branch = record.get("branch", 0)
        if record.get("group") == "hysteresis_probe" and record.get("leg") in ("B", "C"):
            # The intermediate command was issued without taking a camera frame.
            # Do not infer the direction from the two identical exposure settings.
            lens = record["lens"]
            moves = record["moves"]
            if (k == start or previous != record["commands"]["lenses"]
                    or record.get("normalisation") != 0 or len(moves) != 2
                    or moves[0][0] != lens or list(moves[1]) != [lens,previous[lens]]
                    or not 0. < moves[0][1] < 2. or moves[0][1] == previous[lens]
                    or branch != (1 if previous[lens] > moves[0][1] else -1)
                    or branch != (1 if record["leg"] == "C" else -1)):
                raise ValueError("Invalid recorded local reversal.")
            previous = previous | {lens:moves[0][1]}
            approach = 0
        elif "normalisation" in record:
            approach = record["normalisation"]
            # Compact explicitly records zero when every lens is switched off.
            inactive = approach == 0 and branch == 0 and not any(record["commands"]["lenses"].values())
            if type(approach) is not int or (not inactive and (approach not in (-1, 1) or branch not in (0, approach))):
                raise ValueError(f"Inconsistent lens normalisation at frame {k + 1}.")
        else:
            approach = branch if branch and (k == start or record["sign"] == 1) else 0
        powers = record["commands"]["lenses"]
        if powers.keys() != previous.keys() or branch not in (-1, 0, 1):
            raise ValueError(f"Inconsistent command history at frame {k + 1}.")
        for name, value in powers.items():
            if not 0. <= value <= 2.:
                raise ValueError(f"Invalid {name} excitation at frame {k + 1}.")
            # At either end stop there is only one possible arrival direction.
            if 0. < value < 2. and approach:
                directions[name] = approach
            elif previous[name] != value:
                directions[name] = 1 if value > previous[name] else -1
        if record.get("group") == "hysteresis_probe" and directions != record["directions"]:
            raise ValueError("Recorded reversal does not match lens directions.")
        previous = powers
    return commands, directions


class ForwardRenderer:
    """Render arbitrary frames in any order using one private FreeModel."""

    def __init__(self, meta):
        self.meta = meta
        self.level = meta["level"]
        self._targets = {(n, k) for n, keys in meta["hidden"].items() for k in keys}
        if self.level not in LEVEL_COUNTS or len(self._targets) != LEVEL_COUNTS[self.level]:
            raise ValueError("Unexpected set of fitted parameters for this level.")
        self._model = FreeModel()
        design = self._model.prepare("L3")
        self._defaults = design["defaults"]
        self._nominal = self._model.snapshot()["physical"]
        if not self._targets <= self._nominal.keys():
            raise ValueError("Archive and local column use different physical parameters.")

    def close(self):
        self._model.close()

    def settings(self, frame_index):
        return frame_settings(self.meta, frame_index)

    def parameters(self, estimates):
        """Build a fresh complete physical setting for the right-hand column."""
        values = physical_values(estimates)
        if values.keys() != self._targets:
            raise ValueError(f"Expected all {len(self._targets)} {self.level} parameters.")
        return self._nominal | values

    def render(self, frame_index, estimates, noise_seed=None) -> Frame:
        commands, directions = self.settings(frame_index)
        return self.render_commands(commands, directions, estimates, noise_seed)

    def render_commands(self, commands, directions, estimates, noise_seed=None) -> Frame:
        """Render the supplied preview controls, independently of the archive position."""
        if (commands.lenses.keys() != self._defaults.lenses.keys()
                or commands.deflectors.keys() != self._defaults.deflectors.keys()
                or directions.keys() != commands.lenses.keys()
                or any(d not in (-1, 1) for d in directions.values())):
            raise ValueError("Incomplete Free Control commands or lens directions.")
        if (commands.binning not in BINNINGS or not 0. < commands.exposure_ms < float("inf")
                or not -20. <= commands.ht_volts <= 20.
                or any(not 0. <= v <= 2. for v in commands.lenses.values())
                or any(len(xy) != 2 or not all(-10. <= v <= 10. for v in xy)
                       for xy in commands.deflectors.values())):
            raise ValueError("Free Control command outside the camera or column range.")
        return self._model.acquire(commands, self.parameters(estimates), noise_seed, directions)
