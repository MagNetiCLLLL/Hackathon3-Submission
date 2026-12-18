"""Learn L3 scan priorities from explicitly selected, frozen practice evaluations.

The exported model contains only allocation multipliers and provenance. A
training seed gets a separate leave-one-seed-out policy. These priorities
bias candidate selection and cannot alter the camera limit.
"""

import argparse
import json
from math import isclose, isfinite
from operator import index
from pathlib import Path
from statistics import fmean

from environment import HERE
from . import l3_uncertainty

# The historical calibration was derived with the former simulator-specific
# priors. Never load it implicitly into a new run.
MODEL = HERE / "models" / "l3_clean_allocation.json"
VERSION = 1
Z_WEIGHT = 0.65
HALF_RESPONSE = 0.06


def _family(name, key):
    return ("coil." if "deflector" in name else "lens.") + key


def _risk(folder):
    from l1_evaluate import _expected, _read_run, _unique

    archive, sub, fingerprint = _read_run(folder)
    report = json.loads((folder / "evaluation.json").read_bytes(), object_pairs_hook=_unique)
    seed = sub["seed"]
    if (
        sub["level"] != "L3"
        or report["level"] != "L3"
        or report["seed"] != seed
        or report["submission_sha256"] != fingerprint
        or report["acquisitions"] != sub["acquisitions"]
        or report["start"] != archive["start"]
        or report["frames"] != len(archive["frames"])
    ):
        raise ValueError(f"Expected a matching, frozen L3 evaluation in {folder}.")
    expected = _expected("L3")
    by_name = {name: {} for name in expected}
    for row in report["submission"]["rows"]:
        name, key = row["parameter"].split(".")
        if key not in expected.get(name, ()) or key in by_name[name]:
            raise ValueError(f"Duplicate or unknown L3 parameter in {folder}.")
        error, prior = row["abs_error"], row["prior_sigma"]
        if (
            not all(type(v) in (float, int) and isfinite(v) for v in (error, prior))
            or error < 0.0
            or prior <= 0.0
        ):
            raise ValueError("Invalid absolute error or prior scale.")
        # This matches the official clipped per-parameter accuracy loss.
        loss = min(1.0, error / prior)
        if not isclose(1.0 - loss, row["accuracy"], abs_tol=1.0e-10):
            raise ValueError("Stored L3 accuracy and normalized error disagree.")
        by_name[name][key] = loss
    diagnostics = folder / "diagnostics.json"
    raw = json.loads(diagnostics.read_bytes()).get("unscaled_sigma", {}) if diagnostics.exists() else {}
    ratios = []
    families = {}
    for row in report["submission"]["rows"]:
        name, key = row["parameter"].split(".")
        sigma = sub["estimates"][name][key][1]
        if not isfinite(sigma) or sigma <= 0:
            raise ValueError("Invalid training uncertainty.")
        ratios.append(row["abs_error"] / raw.get(row["parameter"], sigma))
        if name != "c2_aperture":
            families.setdefault(_family(name, key), []).append(row["abs_error"] / row["prior_sigma"])
    risk = {}
    for name, fields in by_name.items():
        if fields.keys() != expected[name]:
            raise ValueError(f"Missing evaluation fields for {name}.")
        z_loss = fields.pop("z_mm")
        other = fmean(fields.values()) if fields else z_loss
        risk[name] = Z_WEIGHT * z_loss + (1.0 - Z_WEIGHT) * other
    return seed, risk, fingerprint, ratios, families


def _policy(risks, exclude=None):
    eligible = [v for s, v in sorted(risks.items()) if s != exclude]
    if not eligible:
        return {}
    out = {}
    for name in sorted(eligible[0]):
        # A bounded monotone response limits the effect of one unusual machine.
        cost = fmean(row[name] for row in eligible)
        out[name] = 1.0 + 2.0 * cost / (cost + HALF_RESPONSE)
    return out


def train(folders, output=MODEL):
    """Use one designated frozen fit per practice seed. Never scan run directories."""
    risks, checksums, ratios, families = {}, {}, {}, {}
    for folder in folders:
        seed, risk, fingerprint, errors, grouped = _risk(Path(folder))
        if seed in risks:
            raise ValueError(f"Choose just one L3 evaluation for seed {seed}.")
        risks[seed] = risk
        ratios[seed] = errors
        families[seed] = grouped
        checksums[str(seed)] = fingerprint
    if not risks:
        raise ValueError("Supply at least one L3 evaluation.")

    def calibration(exclude=None):
        # One scale for all targets avoids fitting 52 independent multipliers
        # from only a few columns. The intended coverage is marginal.
        from numpy import quantile

        sample = [v for s, values in ratios.items() if s != exclude for v in values]
        return max(1.0, float(quantile(sample, 0.95)) / 2.0) if sample else 1.0

    def floors(exclude=None):
        # Correlated optical errors can persist after many exposures.
        # Estimate a one-sigma floor from each family in prior units.
        from numpy import quantile

        pooled = {}
        for seed, groups in families.items():
            if seed != exclude:
                for key, samples in groups.items():
                    pooled.setdefault(key, []).extend(samples)
        return {key: float(quantile(data, 0.68)) for key, data in pooled.items()}

    model = dict(
        version=VERSION,
        level="L3",
        training_seeds=sorted(risks),
        submission_sha256=checksums,
        z_weight=Z_WEIGHT,
        half_response=HALF_RESPONSE,
        pooled=_policy(risks),
        interval_multiplier=calibration(),
        sigma_floors=floors(),
        floor_folds={str(s): floors(s) for s in risks},
        interval_folds={str(s): calibration(s) for s in risks},
        leave_one_out={str(s): _policy(risks, exclude=s) for s in sorted(risks)},
    )
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(model, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return model


def weights(seed, path=None):
    """Read the applicable policy without opening practice evaluations or labels."""
    if isinstance(seed, bool) or index(seed) < 0:
        raise ValueError("Expected a nonnegative L3 seed.")
    seed = index(seed)
    source = MODEL if path is None else Path(path)
    if path is None and not source.exists():
        return {}
    model = json.loads(source.read_bytes())
    seeds = model["training_seeds"]
    if (
        model["version"] != VERSION
        or model["level"] != "L3"
        or not seeds
        or any(type(s) is not int or not 0 <= s < 1000 for s in seeds)
        or sorted(set(seeds)) != seeds
        or set(map(str, seeds)) != model["leave_one_out"].keys()
        or set(map(str, seeds)) != model["submission_sha256"].keys()
    ):
        raise ValueError("Invalid L3 allocation model or missing exclusion fold.")
    out = model["leave_one_out"][str(seed)] if seed in seeds else model["pooled"]
    if seed in seeds and len(seeds) == 1:
        return {}
    if (
        not isinstance(out, dict)
        or len(out) != 15
        or any(type(x) not in (int, float) or not 1.0 <= x <= 3.0 for x in out.values())
    ):
        raise ValueError("Invalid L3 scan multipliers.")
    return out


def interval_multiplier(seed, path=None):
    """Estimate a common interval correction from other practice machines."""
    source = Path(path) if path is not None else MODEL
    if path is None and not source.exists():
        return 1.0
    weights(seed, source)
    model = json.loads(source.read_bytes())
    factor = (
        model["interval_folds"][str(seed)]
        if seed in model["training_seeds"]
        else model["interval_multiplier"]
    )
    if not isfinite(factor) or factor < 1.0:
        raise ValueError("Invalid L3 interval correction.")
    return factor


def use_compact_calibration(metadata):
    # An explicitly installed experimental acquisition policy changes the design.
    return (not MODEL.exists() and l3_uncertainty.eligible(metadata)
            and l3_uncertainty.MODEL.is_file())


def apply_intervals(folder):
    """Scale final reporting widths once, without changing the scan policy or estimates."""
    from .l1_protocol import write_json
    from .l1_review import validate_archive
    from .public_design import prior_sigma

    folder = Path(folder)
    metadata = json.loads((folder / "experiment.json").read_bytes())
    sub = json.loads((folder / "submission.json").read_bytes())
    diag = json.loads((folder / "diagnostics.json").read_bytes())
    validate_archive(metadata, sub)
    if metadata["level"] != "L3" or metadata["version"] != 4:
        raise ValueError("Interval correction requires a version 4 image fit.")
    if use_compact_calibration(metadata):
        model = l3_uncertainty.load()
        raw = diag.setdefault("unscaled_sigma", l3_uncertainty.raw_widths(sub))
        result = l3_uncertainty.calibrated(sub, metadata["nominal"], raw, model)
        diag.update(interval_correction=1.0, sigma_floors_prior_units={},
                    uncertainty_model_sha256=l3_uncertainty.fingerprint(model))
        write_json(folder / "diagnostics.json", diag)
        write_json(folder / "submission.json", result)
        return result
    diag.pop("uncertainty_model_sha256", None)
    factor = interval_multiplier(sub["seed"])
    floors = {}
    if MODEL.exists():
        model = json.loads(MODEL.read_bytes())
        floors = (
            model["floor_folds"][str(sub["seed"])]
            if sub["seed"] in model["training_seeds"]
            else model["sigma_floors"]
        )
    raw = diag.setdefault("unscaled_sigma", {})
    for name, params in sub["estimates"].items():
        for key, pair in params.items():
            axis = f"{name}.{key}"
            scale = prior_sigma(key, metadata["nominal"][name])
            floor = 0.0 if name == "c2_aperture" else floors.get(_family(name, key), 0.0)
            if not isfinite(floor) or floor < 0.0:
                raise ValueError("Invalid L3 uncertainty floor.")
            pair[1] = max(factor * raw.setdefault(axis, pair[1]), floor * scale)
            u = pair[1] / scale
            sub["identifiability"][axis] = "well" if u < 0.1 else "coarse" if u < 0.5 else "not"
    diag["interval_correction"] = factor
    diag["sigma_floors_prior_units"] = floors
    write_json(folder / "diagnostics.json", diag)
    write_json(folder / "submission.json", sub)
    return sub


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, metavar="EVALUATED_L3_RUN")
    parser.add_argument("--output", type=Path, default=MODEL)
    args = parser.parse_args()
    try:
        result = train(args.runs, args.output)
    except (KeyError, ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print(
        f"Saved {len(result['pooled'])} L3 component weights and "
        f"{len(result['training_seeds'])} exclusion folds in {args.output}"
    )
