"""Score frozen L1, L2 and L3 practice submissions. No fitting or camera acquisitions."""

import argparse
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean

from titan_app.solvers.l1_review import validate_archive


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON keys are not allowed.")
    return obj


def _read_run(folder):
    archive = json.loads((folder / "experiment.json").read_bytes(), object_pairs_hook=_unique)
    frozen = (folder / "submission.json").read_bytes()
    sub = json.loads(frozen, object_pairs_hook=_unique)
    validate_archive(archive, sub)
    if not 0 <= archive["seed"] < 1000:
        raise ValueError("Only practice seeds 0 through 999 may be evaluated.")
    if set(sub) != {"team", "level", "seed", "acquisitions", "estimates", "identifiability"}:
        raise ValueError("Unexpected or missing submission fields.")
    if not isinstance(sub["team"], str) or not sub["team"].strip():
        raise ValueError("Missing team name.")

    return archive, sub, sha256(frozen).hexdigest()


def _expected(level):
    """Public challenge targets, independent of the archived estimates."""
    lenses = ["diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2"]
    coils = ["image_deflector_upper", "image_deflector_lower"]
    if level in ("L2", "L3"):
        lenses += ["c3_lens", "mini_condenser", "objective_lens"]
        coils += ["beam_deflector_upper", "beam_deflector_lower"]
    if level == "L3":
        lenses += ["c1_lens", "c2_lens"]
        coils.append("gun_deflector")
    fields = {"z_mm", "half_width_mm", "gain"}
    if level == "L3":
        fields.add("hysteresis")
    targets = {name: fields.copy() for name in lenses}
    targets.update({name: {"z_mm", "gain_mT_per_unit", "rotation_deg"} for name in coils})
    if level == "L3":
        targets["c2_aperture"] = {"z_mm"}
    return targets


def _nominal(ref, key):
    # Zero is the no-history nominal baseline. It is outside the L3 draw range.
    return 0.0 if key == "hysteresis" else ref[key]


def _validate(archive, sub, expected, prior_sigma):
    estimates, labels = sub["estimates"], sub["identifiability"]
    hidden = archive["hidden"]
    if (not isinstance(hidden, dict) or hidden.keys() != expected.keys()
            or not isinstance(estimates, dict) or estimates.keys() != expected.keys()):
        raise ValueError(f"Expected exactly the {len(expected)} components for {sub['level']}.")
    fields = {f"{name}.{key}" for name, keys in expected.items() for key in keys}
    if (not isinstance(labels, dict) or labels.keys() != fields
            or any(v not in ("well", "coarse", "not") for v in labels.values())):
        raise ValueError(f"Expected a verdict for each of the {len(fields)} {sub['level']} parameters.")
    baseline = {}
    for name, keys in expected.items():
        if (not isinstance(hidden[name], list) or len(hidden[name]) != len(keys) or set(hidden[name]) != keys
                or not isinstance(estimates[name], dict) or estimates[name].keys() != keys):
            raise ValueError(f"Incorrect parameter keys for {name}.")
        ref = archive["nominal"][name]
        baseline[name] = {}
        for key in keys:
            pair = estimates[name][key]
            if (not isinstance(pair, list) or len(pair) != 2
                    or any(type(x) not in (int, float) or not isfinite(x) for x in pair) or pair[1] <= 0):
                raise ValueError(f"{name}.{key} requires a finite estimate and positive finite sigma.")
            center, width = _nominal(ref, key), prior_sigma(key, ref)
            if type(center) not in (int, float) or not isfinite(center) or not isfinite(width) or width <= 0:
                raise ValueError(f"Invalid nominal value or prior width for {name}.{key}.")
            inside = (.0005 <= pair[0] <= .005 if key == "hysteresis"
                      else abs(pair[0] - center) <= (2.5 + 1e-12) * width)
            if not inside:
                raise ValueError(f"{name}.{key} is outside the published {sub['level']} prior bounds.")
            baseline[name][key] = [center, width]
    return {"estimates": baseline}


def _metrics(result, estimates):
    """Export metrics only. Do not serialize the scorer's truth or signed residuals."""
    rows = []
    for item in result["rows"]:
        name, key = item["parameter"].split(".")
        sigma = estimates[name][key][1]
        error = abs(item["error"])
        rows.append(dict(parameter=item["parameter"], accuracy=item["accuracy"], interval=item["interval"],
                         abs_error=error, prior_sigma=item["prior_sigma"], sigma=sigma,
                         covered_2sigma=error <= 2 * sigma, claimed=item["claimed"]))
    return dict(total=result["total"], accuracy=result["accuracy"], interval=result["interval"],
                coverage_2sigma=fmean(row["covered_2sigma"] for row in rows), rows=rows)


def _main():
    if __name__ != "__main__":
        raise RuntimeError("Practice evaluation is a standalone command only.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", metavar="RUN_DIRECTORY")
    args = parser.parse_args()

    # Freeze and check the entire batch before opening any practice session.
    runs = [(folder, *_read_run(folder)) for folder in args.runs]
    if len({(sub["level"], sub["seed"]) for _, _, sub, _ in runs}) != len(runs):
        raise ValueError("Select one frozen submission per level and practice seed.")
    from titan_app.environment import configure
    from titan_app.solvers.l1_protocol import write_json
    from titan_app.titan import TitanSession

    configure()
    from mlm3.column_oracle.score import prior_sigma, score

    baselines = [_validate(archive, sub, _expected(sub["level"]), prior_sigma) for _, archive, sub, _ in runs]
    print("Level  Seed    Shots    Score  Nominal    Delta  Accuracy  Interval  2-sigma coverage")
    totals = {}
    for (folder, archive, sub, fingerprint), baseline in zip(runs, baselines, strict=True):
        level = sub["level"]
        expected = _expected(level)
        session = TitanSession()
        try:
            design = session.open(sub["seed"], level)
            nominal = design["nominal"]
            if (session.counter.used != 0 or {n: set(k) for n, k in design["hidden"].items()} != expected
                    or any(not isclose(_nominal(nominal[n], k), _nominal(archive["nominal"][n], k), rel_tol=1e-12)
                           for n, keys in expected.items() for k in keys)):
                raise ValueError(f"Archive does not match the public {level} design or fresh counter.")
            truth = session.column.truth()
            if session.refresh_counter().used != 0:
                raise RuntimeError("Unexpected acquisition during evaluation.")
        finally:
            session.close()
        candidate, reference = [_metrics(score(obj, truth, nominal), obj["estimates"])
                                for obj in (sub, baseline)]
        delta = candidate["total"] - reference["total"]
        report = dict(level=level, seed=sub["seed"], acquisitions=sub["acquisitions"],
                      start=archive["start"], frames=len(archive["frames"]),
                      submission_sha256=fingerprint, submission=candidate, baseline=reference, delta=delta)
        write_json(folder / "evaluation.json", report)
        row = [sub["acquisitions"], candidate["total"], reference["total"], delta,
               candidate["accuracy"], candidate["interval"], candidate["coverage_2sigma"]]
        totals.setdefault(level, []).append(row)
        print(f'{level:<5} {sub["seed"]:5d} {row[0]:8d} {row[1]:8.4f} {row[2]:8.4f} {row[3]:+8.4f}'
              f' {row[4]:9.4f} {row[5]:9.4f} {row[6]:12.1%}')
    for level, rows in sorted(totals.items()):
        avg = [fmean(values) for values in zip(*rows)]
        print(f'{level:<5}  Mean {avg[0]:8.1f} {avg[1]:8.4f} {avg[2]:8.4f} {avg[3]:+8.4f}'
              f' {avg[4]:9.4f} {avg[5]:9.4f} {avg[6]:12.1%}')


if __name__ == "__main__":
    try:
        _main()
    except (OSError, KeyError, ValueError, TypeError, OverflowError) as exc:
        raise SystemExit(f"Evaluation refused: {exc}") from exc
