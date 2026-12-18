"""Export a frozen fit using the organisers' titan_column_L*/solve.py format.

The internal submission counts camera images. The competition counts full
acquisition equivalents and reports images separately. No oracle is opened.
"""

from hashlib import sha256
import json
from math import floor, isfinite, sqrt
from pathlib import Path

from titan_app.solvers.l1_evaluate import _expected, _unique
from titan_app.solvers.l1_protocol import write_json
from titan_app.solvers.l1_review import validate_archive
from titan_app.titan import BINNINGS


class MissingBudget(ValueError):
    """The archive lacks a cost or settings for some paid exposures."""


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def cost(exposure_s=0.01, binning=8):
    """Full acquisitions charged by the L1, L2 and L3 solve.py templates."""
    if not _number(exposure_s) or exposure_s <= 0 or type(binning) is not int or binning not in BINNINGS:
        raise ValueError("Invalid camera exposure or binning.")
    return max(1, floor(exposure_s / 5.0 + 1e-9)) / sqrt(binning)


def prior_sigma(key, nominal):
    """Published prior widths in the units of the corresponding fit."""
    if key == "half_width_mm":
        return .15 * nominal.get(key, 1.)
    if key == "gain_mT_per_unit":
        return .10 * nominal.get(key, .1)
    return {"z_mm": 2., "gain": .05, "hysteresis": .002, "rotation_deg": 5.}[key]


def _labels(meta, estimates):
    targets = _expected(meta["level"])
    hidden = meta["hidden"]
    if (not isinstance(estimates, dict) or estimates.keys() != targets.keys()
            or not isinstance(hidden, dict) or hidden.keys() != targets.keys()):
        raise ValueError("Expected exactly the challenge elements for this level.")
    labels = {}
    for name, keys in targets.items():
        if (not isinstance(hidden[name], list) or len(hidden[name]) != len(keys) or set(hidden[name]) != keys
                or not isinstance(estimates[name], dict) or estimates[name].keys() != keys):
            raise ValueError(f"Invalid parameters for {name}.")
        for key, pair in estimates[name].items():
            if not isinstance(pair, list) or len(pair) != 2 or not all(map(_number, pair)) or pair[1] <= 0:
                raise ValueError(f"Invalid estimate or uncertainty for {name}.{key}.")
            prior = prior_sigma(key, meta["nominal"][name])
            if not _number(prior) or prior <= 0:
                raise ValueError(f"Invalid prior for {name}.{key}.")
            ratio = pair[1] / prior
            labels[f"{name}.{key}"] = "well" if ratio < .1 else "coarse" if ratio < .5 else "not"
    return labels


def _archived_cost(folder, meta, frozen):
    # The server's cumulative total includes retries and discarded frames.
    if meta.get("budget_used") is not None:
        return meta["budget_used"]
    frames = meta["frames"]
    if frames[-1]["count"] == meta["acquisitions"] and frames[-1].get("budget_used") is not None:
        return frames[-1]["budget_used"]

    message = "Missing exposure records. Supply the official cumulative budget_used."
    if meta["start"] == 1 and (folder / "forward_match.json").is_file():
        ref = json.loads((folder / "forward_match.json").read_bytes(), object_pairs_hook=_unique)
        if (ref.get("reference_count") != 1 or ref.get("acquisitions") != meta["acquisitions"]
                or ref.get("submission_sha256") != sha256(frozen).hexdigest()):
            raise MissingBudget(message)
        frames = [dict(count=1, commands=ref.get("commands")), *frames]
    if len(frames) != meta["acquisitions"]:
        raise MissingBudget(message)
    total = 0.
    for i, frame in enumerate(frames, 1):
        cmd = frame.get("commands")
        if (frame["count"] != i or not isinstance(cmd, dict)
                or not _number(cmd.get("exposure_ms")) or "binning" not in cmd):
            raise MissingBudget(message)
        total += cost(cmd["exposure_ms"] / 1000., cmd["binning"])
    return total


def export(folder, *, output=None, budget_used=None, team=None, seconds=None) -> Path:
    """Publish a separate competition JSON. Leave frozen inputs untouched.

    Pass cumulative server budget and wall time whenever available. For
    historical runs omit unknown elapsed time and reject incomplete costs.
    """
    folder = Path(folder)
    meta = json.loads((folder / "experiment.json").read_bytes(), object_pairs_hook=_unique)
    frozen = (folder / "submission.json").read_bytes()
    sub = json.loads(frozen, object_pairs_hook=_unique)
    validate_archive(meta, sub)
    level, seed = meta["level"], meta["seed"]
    if team is None:
        team = sub.get("team")
    if not isinstance(team, str) or not team.strip():
        raise ValueError("A team name is required.")
    labels = _labels(meta, sub.get("estimates"))
    if budget_used is None:
        budget_used = _archived_cost(folder, meta, frozen)
    if not _number(budget_used) or budget_used <= 0:
        raise ValueError("Expected a positive, finite full-acquisition budget_used.")
    payload = dict(team=team, level=level, seed=seed, acquisitions=round(budget_used, 3),
                   images=meta["acquisitions"])
    if seconds is None:
        seconds = meta.get("elapsed_seconds", meta.get("seconds"))
    if seconds is not None:
        if not _number(seconds) or seconds < 0:
            raise ValueError("Expected nonnegative elapsed seconds.")
        payload["seconds"] = round(seconds, 1)
    payload.update(estimates=sub["estimates"], identifiability=labels)
    path = folder / f"{level}_{seed}.json" if output is None else Path(output)
    protected = ("experiment.json", "submission.json", "initial_submission.json", "forward_match.json")
    if path.resolve() in {(folder / name).resolve() for name in protected}:
        raise ValueError("The competition export must not overwrite the frozen archive.")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, payload)
    return path
