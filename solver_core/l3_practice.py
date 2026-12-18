"""Pooled L3 training statistics. Evaluation uses no practice session."""

from dataclasses import dataclass
from functools import lru_cache
import json
from math import isfinite

from environment import HERE
from .public_design import prior_sigma


# The challenge publishes a scoring scale and truncation, but no exact
# lower endpoint. A hysteresis fraction is nonnegative by the field convention.
HYSTERESIS_SIGMA = prior_sigma("hysteresis", {})
HYSTERESIS_MAX = 2.5 * HYSTERESIS_SIGMA


@dataclass(frozen=True)
class PracticePrior:
    mean: float
    sd: float
    bins: tuple[float, ...]
    counts_per_ms: float


@lru_cache(maxsize=1)
def practice_prior():
    path = HERE / "models" / "l3_practice.json"
    data = json.loads(path.read_bytes())
    prior = PracticePrior(
        data["hysteresis_mean"], data["hysteresis_sd"], tuple(data["hysteresis_bin_means"]),
        data["reference_counts_per_ms"],
    )
    if (
        data["version"] != 1 or data["level"] != "L3"
        or data["training_seeds"] != list(range(800, 830))
        or data["lens_count"] != 9 * len(data["training_seeds"])
        or not 0 < data["reference_frames"] <= len(data["training_seeds"])
        or not isfinite(prior.counts_per_ms) or prior.counts_per_ms <= 0
        or not 0 < prior.sd < HYSTERESIS_MAX
        or not 0 < prior.mean < HYSTERESIS_MAX
        or len(prior.bins) < 2 or tuple(sorted(prior.bins)) != prior.bins
        or not all(0 < v <= HYSTERESIS_MAX for v in prior.bins)
    ):
        raise ValueError("Invalid L3 practice statistics. Rerun train_l3_practice.py offline.")
    return prior
