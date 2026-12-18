"""Shorter L3 protocol retaining both lens approach directions."""

from dataclasses import replace
from math import isfinite

from titan_app.calibration.calibration_plan import C3, DL, GUN, IL, OL, OPTICS, P1, P2, Plan, STEER

# The prior estimates gain from the first 12 frames. Vary the drive across
# the turnover in the centroid response to distinguish gain from position.
GUN_TARGETS = (0.70, 1.0, 1.4, 1.75, 2.1, 2.6, 3.0, 3.4)
COMPACT_MINIMUM = 210
FULL_MINIMUM = 298
PREFIX = 51
SELECTIVE = "selective_v1"

# Same-electron tests on five archived columns. Keep untested drives, tiny
# pupils, drift references, held-out images and all diffraction orders native.
_BINNING = {DL: {.36: 2, .55: 4, .75: 4}, IL: {.37: 2, .57: 4},
            OL: {.074: 2, .107: 4, .147: 4}, P1: {.37: 2}, P2: {.71: 2}}


def selective_binning(step):
    if step.group == "baseline" and step.mode in ("sample_in", "return"):
        return 4
    if step.group in _BINNING and step.mode in STEER and not step.commands.specimen:
        active = [n for n, u in step.commands.lenses.items() if u]
        if active == [step.group]:
            return _BINNING[step.group].get(step.commands.lenses[step.group], 1)
    return 1


def acquisition_step(step, metadata):
    """Set the detector grid before requesting a picture, including retries."""
    policy = metadata.get("sampling_policy")
    if policy is not None:
        if policy != SELECTIVE or metadata.get("native_4k"):
            raise ValueError("Unsupported or conflicting L3 sampling policy.")
        if step.group == "c2_refine":
            return step
        b = selective_binning(step)
    else:
        b = 1 if metadata.get("native_4k") else step.commands.binning
    if b != step.commands.binning:
        return replace(step, commands=replace(step.commands, binning=b))
    return step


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


def anchor_packets(steps):
    """Pair the two lens approaches at each public Compact anchor setting."""
    up, down = ([s for s in steps if s.group == "anchor" and s.branch == sign] for sign in (1, -1))
    if not up or any(a.sign != 1 or a != replace(b, branch=1) for a, b in zip(up, down, strict=True)):
        raise ValueError("Expected matched Compact anchor settings.")
    return list(zip(up, down, strict=True))


def initial_steps(defaults, meta):
    from titan_app.imaging.image_series import first_steps

    series = first_steps(defaults, reduced_drive=meta.get("reduced_drive", False))
    if meta.get("adaptive") and not meta.get("compact"):
        raise ValueError("The early policy needs Compact steering.")
    if not meta.get("compact"):
        return list(series)
    steps = [s for s in series if s.sign > 0 or not single_steering(s)]
    if not meta.get("adaptive"):
        return steps
    if "anchor_order" not in meta:
        # Before frame 52 reserve the full Compact allowance, including fallback.
        if len(meta.get("frames", [])) > PREFIX:
            raise ValueError("Missing early anchor choices.")
        return steps
    packets = anchor_packets(steps)
    order = meta["anchor_order"]
    if (not isinstance(order, list) or any(type(j) is not int or not 0 <= j < len(packets) for j in order)
            or len(set(order)) != len(order)
            or {packets[j][0].mode for j in order} != {p[0].mode for p in packets}):
        raise ValueError("Invalid early anchor choices or missing lens coverage.")
    anchors = [s for j in order for s in packets[j]]
    return steps[:PREFIX] + anchors + [s for s in steps[PREFIX:] if s.group != "anchor"]


def minimum(defaults, metadata):
    return len(initial_steps(defaults, metadata)) + (2 * len(GUN_TARGETS) if metadata.get("compact") else 0)


def compact_charge(sampling):
    """Price every mandatory command, independent of the unknown gun gain."""
    from titan_app.calibration.calibration_plan import ALL
    from titan_app.solvers.competition import cost
    from titan_app.titan import Commands

    defaults = Commands(dict.fromkeys(ALL, 1.), dict.fromkeys((*STEER, GUN), (0., 0.)), True, 0., 10., 8)
    meta = dict(compact=True, reduced_drive=True, gun_gain_prediction=.1,
                native_4k=sampling == "native", sampling_policy=SELECTIVE if sampling == "selective" else None)
    return sum(cost(s.commands.exposure_ms / 1000, s.commands.binning) for s in steering_plan(defaults, meta))


def steering_plan(defaults, metadata):
    """Reconstruct the exact commanded series, including gain-scaled probes."""
    steps = initial_steps(defaults, metadata)
    if metadata.get("compact"):
        steps.extend(gun_steps(defaults, metadata["gun_gain_prediction"]))
    steps = [acquisition_step(step, metadata) for step in steps]
    if metadata.get("auto_exposure"):
        from titan_app.solvers.exposure_policy import adapt_steps

        return adapt_steps(steps, metadata["reference_rate"], mixed=metadata.get("sampling_policy") == SELECTIVE)
    return steps
