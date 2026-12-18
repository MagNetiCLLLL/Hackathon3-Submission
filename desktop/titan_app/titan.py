"""Single-session interface to the official Titan challenge, option B."""

from dataclasses import dataclass
import logging
from operator import index
from time import monotonic

from titan_app.environment import configure

LEVEL_COUNTS = {"L1": 18, "L2": 33, "L3": 52}
DEFAULT_LEVEL = "L3"
DEFAULT_SEED = 3
EXPOSURE_MS = 10.0
BINNING = 8
BINNINGS = (1, 2, 4, 8, 16)
# A missing API budget means counting only. CLI callers can still opt into a cap.
ACQUISITION_LIMIT = None


class MissingImageError(ValueError):
    """The camera returned no image. The public counter may still have advanced."""


@dataclass(frozen=True)
class AcquisitionCounter:
    """One immutable snapshot of the challenge's public acquisition counter."""

    used: int
    limit: int | None = None

    @classmethod
    def from_info(cls, info, limit=ACQUISITION_LIMIT):
        used = index(info["acquisitions"])
        # Newer servers meter full-frame equivalents separately from the image count.
        image_cap = None if "budget_used" in info else info.get("budget")
        cap = min((index(n) for n in (limit, image_cap) if n is not None), default=None)
        if used < 0 or (cap is not None and cap < 0):
            raise ValueError("Acquisition count and limit must be non-negative.")
        return cls(used, cap)

    @property
    def remaining(self):
        return None if self.limit is None else max(0, self.limit - self.used)

    @property
    def can_acquire(self):
        return self.limit is None or self.used < self.limit

    def require(self, n):
        n = index(n)
        if n < 0:
            raise ValueError("Required acquisitions must be non-negative.")
        if self.remaining is not None and n > self.remaining:
            raise ValueError(f"Need {n} acquisitions. Only {self.remaining} remain.")


def is_practice(seed):
    return 0 <= seed < 1000


def lens_directions(lenses, history):
    """Recover the last approach direction from public commands, including scans."""
    previous = dict.fromkeys(lenses, 1.0)
    directions = dict.fromkeys(lenses, 1)
    for name, value in history:
        if previous[name] != value:
            directions[name] = 1 if value > previous[name] else -1
            previous[name] = value
    return directions


def normalised_directions(lenses, branch):
    """The requested approach, with only one possible direction at either end stop."""
    if isinstance(branch, bool) or branch not in (-1, 1):
        raise ValueError("Lens normalisation requires a branch of +1 or -1.")
    if any(not 0. <= value <= 2. for value in lenses.values()):
        raise ValueError("A lens excitation must be between 0 and 2.")
    return {name: -1 if value == 0. else 1 if value == 2. else branch
            for name, value in lenses.items()}


@dataclass(frozen=True)
class Commands:
    lenses: dict[str, float]
    deflectors: dict[str, tuple[float, float]]
    specimen: bool
    ht_volts: float
    exposure_ms: float
    binning: int

    @classmethod
    def from_state(cls, state, exposure_ms=EXPOSURE_MS, binning=BINNING):
        return cls(dict(state["lens"]), {k: tuple(v) for k, v in state["deflector"].items()},
                   state["specimen_in"], state["ht_offset_V"], exposure_ms, binning)


@dataclass
class Frame:
    level: str
    seed: int | None
    count: int
    budget: int | None
    commands: Commands
    shot: dict


class TitanSession:
    """Own one harness. The official in-process twin is shared across handles."""

    def __init__(self, on_counter=None):
        self.column = None
        self.counter = None
        self.on_counter = on_counter
        self.lens_history = []
        self.budget_used = None
        self._started = None
        self.run_guard = None

    @property
    def elapsed_seconds(self):
        return None if self._started is None else monotonic() - self._started

    def info(self):
        """Read the public session metadata and synchronise the local counter."""
        if self.column is None:
            raise RuntimeError("Open a challenge before reading its counter.")
        try:
            info = self.column.info()
            counter = AcquisitionCounter.from_info(info)
        except Exception:
            self._publish(None)
            raise
        if info.get("budget_used") is not None:
            self.budget_used = float(info["budget_used"])
        elif counter.used == 0:
            self.budget_used = 0.
        elif self.counter is None or self.counter.used != counter.used:
            self.budget_used = None
        self._publish(counter)
        if self.run_guard is not None:
            self.run_guard.observe(info)
        return info

    def _publish(self, counter):
        if self.counter != counter:
            self.counter = counter
            if self.on_counter:
                self.on_counter(counter)

    def refresh_counter(self):
        """Read the current count without taking an image. Call on the column worker."""
        self.info()
        return self.counter

    def close(self):
        if self.column is not None:
            self.column.stop()
            self.column = None
            self.counter = None
        self.budget_used = self._started = None

    def open(self, seed, level=DEFAULT_LEVEL):
        configure()
        from mlm3.column_oracle.twin import ColumnControl, open_titan

        if level not in LEVEL_COUNTS:
            raise ValueError(f"Unknown Titan level {level!r}.")
        self.close()
        self.lens_history.clear()
        self._started = monotonic()
        self.column = ColumnControl(open_titan(level, seed=seed, prefer="harness"))
        c = self.column
        info = self.info()
        if info["seed"] != seed or info["level"] != level:
            raise RuntimeError("The twin returned an unexpected level or seed.")
        return {"info": info, "elements": c.elements(), "nominal": c.nominal(),
                "hidden": c.hidden_parameters(), "defaults": Commands.from_state(c.state())}

    def start(self, seed, level=DEFAULT_LEVEL):
        design = self.open(seed, level)
        # A new L3 reference always approaches from zero, including Restore seed.
        frame = (self.acquire(design["defaults"], normalisation=1) if level == "L3"
                 else self._capture(EXPOSURE_MS, BINNING))
        # Reference data is optional. Keep it separate from the design and the image.
        truth = None
        if is_practice(frame.seed):
            try:
                truth = self.column.truth()
            except (PermissionError, RuntimeError, ValueError, OSError) as exc:
                logging.warning("Practice truth unavailable for %s seed %d (%s)",
                                frame.level, frame.seed, type(exc).__name__)
        return design, frame, truth

    def reset(self, *, normalisation=0):
        self.refresh_counter().require(1)
        before = self.column.state()["lens"]
        if normalisation != 0:
            normalised_directions(before, normalisation)  # Validate before changing controls.
        self.column.reset()
        lenses = self.column.state()["lens"]
        for name, value in lenses.items():
            if before[name] != value:
                self.lens_history.append((name, value))
        if normalisation != 0:
            self.normalise_lenses(lenses, normalisation)
        return self._capture(EXPOSURE_MS, BINNING)

    def move_lens(self, name, value):
        """Move one lens without an exposure and preserve its applied L3 history."""
        if self.column is None:
            raise RuntimeError("Open a challenge before moving a lens.")
        value = float(value)
        if not 0.0 <= value <= 2.0:
            raise ValueError("A lens excitation must be between 0 and 2.")
        before = self.column.state()
        previous = before["lens"][name]
        if value == previous:
            return previous
        self.column.set_lens(name, value)
        after = self.column.state()
        applied = after["lens"][name]
        if applied != previous:
            self.lens_history.append((name, applied))
        if after["acquisitions"] != before["acquisitions"]:
            self.refresh_counter()
            raise RuntimeError("The acquisition count changed during a lens move.")
        if applied != value:
            raise RuntimeError(f"Lens readback mismatch for {name}: requested {value}, got {applied}.")
        return applied

    def _approach_lens(self, name, value, direction):
        if 0. < value < 2.:
            self.move_lens(name, 0. if direction > 0 else 2.)
        self.move_lens(name, value)

    def _restore_lenses(self, previous, start):
        """Recover even a write that took effect before its acknowledgement failed."""
        directions = lens_directions(previous, self.lens_history[:start])
        expected = previous | dict(self.lens_history[start:])
        actual = self.column.state()["lens"]
        self.lens_history.extend((n, v) for n, v in actual.items() if expected[n] != v)
        current = lens_directions(previous, self.lens_history)
        failed = []
        for name, value in previous.items():
            if actual[name] == value and current[name] == directions[name]:
                continue
            try:
                self._approach_lens(name, value, directions[name])
            except Exception:
                failed.append(name)
        if failed:
            raise RuntimeError(f"Could not restore lenses: {', '.join(failed)}.")

    def normalise_lenses(self, lenses, branch=1):
        """Drive every lens to its target via the selected endpoint without taking a frame."""
        if self.column is None:
            raise RuntimeError("Open a challenge before normalising lenses.")
        before = self.column.state()
        previous = dict(before["lens"])
        if lenses.keys() != previous.keys():
            raise ValueError("Normalisation requires the complete set of lenses.")
        targets = dict(lenses)
        directions = normalised_directions(targets, branch)
        start = len(self.lens_history)
        try:
            for name, value in targets.items():
                self._approach_lens(name, value, directions[name])
            after = self.column.state()
            if after["acquisitions"] != before["acquisitions"]:
                self.refresh_counter()
                raise RuntimeError("The acquisition count changed during lens normalisation.")
            if after["lens"] != targets:
                raise RuntimeError("Lens readback mismatch after normalisation.")
        except Exception:
            self._restore_lenses(previous, start)
            raise
        return directions

    def apply_commands(self, commands):
        """Move the column without exposing the detector, including on a rollback."""
        c = self.column
        before = Commands.from_state(c.state())
        for name, value in commands.lenses.items():
            if value != before.lenses[name]:
                c.set_lens(name, value)
                self.lens_history.append((name, value))
        for name, xy in commands.deflectors.items():
            if xy != before.deflectors[name]:
                c.set_deflector(name, *xy)
        if commands.specimen != before.specimen:
            c.set_specimen(commands.specimen)
        if commands.ht_volts != before.ht_volts:
            c.set_ht_offset(commands.ht_volts)

    def acquire(self, commands, *, normalisation=0):
        self.refresh_counter().require(1)
        if self.run_guard is not None:
            self.run_guard.check_charge(commands.exposure_ms, commands.binning)
        if normalisation != 0:
            self.normalise_lenses(commands.lenses, normalisation)
        self.apply_commands(commands)
        return self._capture(commands.exposure_ms, commands.binning)

    def _capture(self, exposure_ms, binning):
        before = self.counter
        previous_cost = self.budget_used
        before.require(1)
        if self.run_guard is not None:
            self.run_guard.check_charge(exposure_ms, binning)
        try:
            shot = self.column.acquire(exposure_s=exposure_ms / 1000, binning=binning)
        finally:
            # An exposure can be charged even when the image transfer fails.
            after = self.refresh_counter()
            if self.budget_used is None and previous_cost is not None and after.used == before.used + 1:
                from titan_app.solvers.competition import cost
                self.budget_used = previous_cost + cost(exposure_ms / 1000, binning)
            if self.run_guard is not None and after.used != before.used:
                self.run_guard.paid()
        if shot is None or shot.get("image") is None or not shot["image"].size:
            raise MissingImageError("Camera returned no image.")
        state = self.column.state()
        if after.used != before.used + 1 or state["acquisitions"] != after.used:
            raise RuntimeError("Challenge acquisition count changed unexpectedly. Scan stopped.")
        applied = Commands.from_state(state, shot["exposure_s"] * 1000, shot["binning"])
        return Frame(state["level"], state["seed"], after.used, after.limit, applied, shot)
