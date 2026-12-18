"""Shorter L3 protocol retaining both lens approach directions."""

from dataclasses import replace
from math import isfinite

from .calibration_plan import C3, GUN, OPTICS, Plan

# The prior estimates gain from the first 12 frames. Vary the drive across
# the turnover in the centroid response to distinguish gain from position.
GUN_TARGETS = (0.70, 1.0, 1.4, 1.75, 2.1, 2.6, 3.0, 3.4)
COMPACT_MINIMUM = 210
FULL_MINIMUM = 298


def single_steering(step):
    """Only isolated downstream lenses and their anchor scans use one sign."""
    return step.group in (*OPTICS, "anchor") and step.group != C3


def gun_steps(defaults, gain):
    if not isfinite(gain) or gain <= 0:
        raise ValueError("Invalid gun gain prediction.")
    plan = Plan(defaults)
    # Bound the scale as a whole, so extreme priors still give eight
    # distinct magnitudes. Match each drive with its exact opposite.
    scale = max(0.75, min(1.25, 0.1 / gain))
    for target in GUN_TARGETS:
        plan.add("gun_sweep", f"drive_{target:g}", coils={GUN: (round(target * scale, 5), 0.0)})
    return [replace(s, commands=replace(s.commands, exposure_ms=10.0, binning=1)) for s in plan.steps]


def initial_steps(defaults, meta):
    from .image_series import first_steps

    series = first_steps(defaults, reduced_drive=meta.get("reduced_drive", False))
    if not meta.get("compact"):
        return list(series)
    return [s for s in series if s.sign > 0 or not single_steering(s)]


def minimum(defaults, metadata):
    return len(initial_steps(defaults, metadata)) + (2 * len(GUN_TARGETS) if metadata.get("compact") else 0)


def steering_plan(defaults, metadata):
    """Reconstruct the exact commanded series, including gain-scaled probes."""
    steps = initial_steps(defaults, metadata)
    if metadata.get("compact"):
        steps.extend(gun_steps(defaults, metadata["gun_gain_prediction"]))
    return steps
