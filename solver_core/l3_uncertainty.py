"""Final reporting of Compact L3 uncertainties, independent of the camera and policy."""

from hashlib import sha256
import json
from math import isfinite

from environment import HERE
from .public_design import prior_sigma


MODEL = HERE / "models" / "l3_uncertainty.json"
PROFILE = "L3 Compact, one adaptive round"


def eligible(archive):
    """This calibration was measured on the complete, single-round Compact scan."""
    if not (archive.get("level") == "L3" and archive.get("version") == 4 and not archive.get("native_4k")
            and archive.get("compact") and archive.get("refit_only") and archive.get("reduced_drive")):
        return False
    stages = archive.get("rounds", [])
    size = len(archive["frames"])
    # Same Compact estimator and adaptive round, with an optional independent
    # measurement. Apply its covariance reduction before the reporting scales.
    if len(stages) >= 2 and stages[-2].get("name") == "Open pupil":
        from .aperture_update import N_OPEN
        if stages[-2].get("start") != 266 or stages[-2].get("count") != N_OPEN:
            return False
        return (stages[-1].get("name") == "Adaptive round 1"
                and stages[-1].get("start") == 266 + N_OPEN
                and 0 < size - 266 - N_OPEN <= 32
                and stages[-1].get("count") == size - 266 - N_OPEN)
    return (len(stages) > 0 and stages[-1].get("name") == "Adaptive round 1"
            and stages[-1].get("start") == 266 and 266 < size <= 298
            and stages[-1].get("count") == size - 266)


def load(path=None):
    model = json.loads((MODEL if path is None else path).read_bytes())
    seeds, factors = model["training_seeds"], model["scales"]
    if (model["version"] != 1 or model["profile"] != PROFILE
            or not seeds or any(type(s) is not int or not 0 <= s < 1000 for s in seeds)
            or sorted(set(seeds)) != seeds or not isinstance(factors, dict) or len(factors) != 52
            or any(type(v) not in (float, int) or not isfinite(v) or v <= 0 for v in factors.values())):
        raise ValueError("Invalid Compact uncertainty model.")
    return model


def fingerprint(model):
    return sha256(json.dumps(model, sort_keys=True, allow_nan=False).encode()).hexdigest()


def raw_widths(sub):
    return {f"{n}.{k}": pair[1] for n, fields in sub["estimates"].items() for k, pair in fields.items()}


def calibrated(sub, nominal, raw, model):
    """Return a copy. Always start from the unmodified covariance, even on replay."""
    if (sub.get("level") != "L3" or raw.keys() != model["scales"].keys()
            or raw.keys() != raw_widths(sub).keys() or len(raw) != 52):
        raise ValueError("Unexpected Compact calibration targets.")
    estimates, labels = {}, {}
    for name, fields in sub["estimates"].items():
        estimates[name] = {}
        for key, (value, _) in fields.items():
            axis = f"{name}.{key}"
            sd = raw[axis] * model["scales"][axis]
            if not isfinite(sd) or sd <= 0:
                raise ValueError(f"Invalid calibrated uncertainty for {axis}.")
            estimates[name][key] = [value, sd]
            ratio = sd / prior_sigma(key, nominal[name])
            labels[axis] = "well" if ratio < 0.1 else "coarse" if ratio < 0.5 else "not"
    return dict(sub, estimates=estimates, identifiability=labels)


def matches(archive, sub, diagnostics):
    """A complete current fit must match the current model and all 52 original widths."""
    model = load()
    if diagnostics.get("uncertainty_model_sha256") != fingerprint(model):
        return False
    expected = calibrated(sub, archive["nominal"], diagnostics["unscaled_sigma"], model)
    return sub == expected
