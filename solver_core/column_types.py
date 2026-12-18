"""Public command and camera frame records shared by the GUI and solver."""

from dataclasses import dataclass


EXPOSURE_MS = 10.0
BINNING = 8
BINNINGS = (1, 2, 4, 8, 16)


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
