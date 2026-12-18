"""Read-only solver snapshots and the final pair of already captured frames."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from threading import Lock

import numpy as np

from titan_app.titan import Frame


class EstimateSnapshot(dict):
    """Copy a completed estimate and its one-sigma widths into physical units."""

    def __init__(self, estimates, *, sigmas=None, stage="Fit"):
        from titan_app.solvers.forward_render import physical_values

        super().__init__(physical_values(estimates))
        self.stage = stage
        self.sigmas = {}
        for axis in self:
            name, key = axis
            value = estimates[name][key]
            width = value[1] if isinstance(value, (list, tuple)) else None
            if sigmas is not None:
                width = sigmas.get(name, {}).get(key, width)
            # A missing or invalid width is unknown, never evidence of convergence.
            if isinstance(width, Real) and not isinstance(width, bool) and isfinite(width) and width >= 0:
                self.sigmas[axis] = float(width)


class PreviewBuffer:
    """Keep just the latest frame and settings. Only the GUI thread drains them."""

    def __init__(self):
        self.lock = Lock()
        self.enabled = False
        self.latest = self.settings = self.estimates = None

    def enable(self, enabled):
        with self.lock:
            self.enabled = enabled
            self.latest = None

    def publish(self, challenge=None, free=None, *, settings=None, estimates=None):
        with self.lock:
            if self.enabled and (challenge is not None or free is not None):
                self.latest = challenge, free
            if settings is not None:
                self.settings = settings
            if estimates is not None:
                self.estimates = estimates

    __call__ = publish

    def take(self):
        with self.lock:
            snapshot = self.latest, self.settings, self.estimates
            self.latest = self.settings = self.estimates = None
            return snapshot


def publish_frame(callback, frame, *, count=None, reference=None, estimates=None, noise_seed=None):
    """Keep the image-only callback contract for archive and non-GUI consumers."""
    image = (frame.count if count is None else count, frame.shot)
    images = (image,) if reference is None else (reference, image)
    if isinstance(callback, PreviewBuffer):
        trial = image[0] if reference is not None else None
        settings = (images[0][0], frame.commands, trial, noise_seed)
        # Matching changes candidate values but carries forward the fit's widths.
        fit = EstimateSnapshot(estimates, stage="Match trial") if estimates is not None else None
        callback.publish(*images, settings=settings, estimates=fit)
    else:
        callback(*images)


def publish_fit(camera, estimates, *, sigmas=None, stage="Fit"):
    """Publish a checkpoint from a camera or a replay's preview buffer."""
    callback = getattr(camera, "on_preview", camera)
    if isinstance(callback, PreviewBuffer):
        callback.publish(estimates=EstimateSnapshot(estimates, sigmas=sigmas, stage=stage))


def comparison_region(first, second):
    """Return the same detector square around both beams, including any displacement."""
    if first.shape != second.shape or first.ndim != 2 or first.shape[0] != first.shape[1]:
        raise ValueError("Matched views require equal square detector shapes.")
    size = first.shape[0]
    rows, cols = (np.flatnonzero(np.any(first, axis=ax) | np.any(second, axis=ax)) for ax in (1, 0))
    if not rows.size:
        return 0, 0, size
    span = max(rows[-1] - rows[0], cols[-1] - cols[0]) + 1
    width = min(size, 2 ** int(np.ceil(np.log2(max(24, 1.3 * span)))))
    def start(a):
        return int(np.clip((a[0] + a[-1] + 1 - width) // 2, 0, size - width))
    return start(rows), start(cols), width


@dataclass(frozen=True)
class SolutionPreview:
    """The reference exposure and its independent simulation at identical controls.

    Simulations includes the final image and all other full-model renders
    performed by the solver. The challenge count remains session-owned.
    """

    challenge: Frame
    simulation: Frame
    directions: dict[str, int]
    noise_seed: int
    simulations: int = 1

    def __post_init__(self):
        ref, sim = self.challenge, self.simulation
        if ref.seed is None or sim.seed is not None or sim.level not in (ref.level, "L3"):
            raise ValueError("Expected one challenge image and its independent model image.")
        if ref.commands != sim.commands or ref.shot["image"].shape != sim.shot["image"].shape:
            raise ValueError("The fitted image must use the same controls and detector as the reference.")
        if (self.directions.keys() != ref.commands.lenses.keys()
                or not all(v in (-1, 1) for v in self.directions.values())):
            raise ValueError("The fitted image requires a direction for every lens.")
        if not 0 <= self.noise_seed <= 2_147_483_647 or self.simulations < 1:
            raise ValueError("Invalid fitted image sampling seed or simulation count.")
