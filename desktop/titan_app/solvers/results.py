"""Publish review assets after the numerical result has been frozen.

No camera or scorer sessions are opened here. Only practice runs with a
separate, complete reference can display agreement with Truth.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from titan_app.solvers.competition import export, prior_sigma
from titan_app.solvers.l1_evaluate import _unique
from titan_app.titan import is_practice


def _read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique)


def practice_reference(folder, path):
    """Bind an external practice readout to this fit or its unchanged first fit."""
    folder = Path(folder)
    submission = _read(folder / "submission.json")
    if not is_practice(submission["seed"]):
        raise ValueError("Truth is only available for practice seeds.")
    ref = _read(Path(path))
    hashes = {sha256((folder / "submission.json").read_bytes()).hexdigest()}
    trace = folder / "forward_match.json"
    if trace.is_file():
        match = _read(trace)
        if match["submission_sha256"] in hashes:
            hashes.add(match["initial_sha256"])
    if (ref["seed"] != submission["seed"] or ref["level"] != submission["level"]
            or ref["submission_sha256"] not in hashes):
        raise ValueError("Practice reference does not match the frozen calibration.")
    return ref["truth"]


def _vector(mapping, axes):
    """Support GUI tuple keys, dotted names and nested public practice values."""
    if not isinstance(mapping, dict):
        raise ValueError("Expected a complete parameter mapping.")
    flat = {}
    for name, value in mapping.items():
        if isinstance(value, dict):
            flat.update({(name, key): v for key, v in value.items()})
        else:
            key = tuple(name.split(".")) if isinstance(name, str) else name
            flat[key] = value
    if set(axes) != flat.keys():
        raise ValueError("The parameter set does not match this level.")
    values = np.array([flat[k] for k in axes], dtype=float)
    if values.shape != (len(axes),) or not np.all(np.isfinite(values)):
        raise ValueError("Expected one finite value per parameter.")
    return values


def accuracy_stages(folder, meta, sub, truth):
    """Compute the accuracy part of the published score, with each prior in its own units."""
    if not is_practice(meta["seed"]):
        raise ValueError("Practice truth cannot be used for a blind seed.")
    axes = [(n, k) for n, fields in sub["estimates"].items() for k in fields]
    expected = _vector(truth, axes)
    sigma = np.array([prior_sigma(k, meta["nominal"][n]) for n, k in axes])
    stages = []

    def append(label, center):
        accuracy = 100 * np.maximum(0, 1 - np.abs(_vector(center, axes) - expected) / sigma)
        stages.append((label, accuracy))

    for stage, label in (("initial", "Initial prior"), ("reference", "Reference prior"),
                         ("drift", "Drift prior")):
        prior = folder / f"prior_{stage}.json"
        if prior.is_file():
            append(label, _read(prior)["center"])

    def values(fit):
        return {(n, k): pair[0] for n, fields in fit["estimates"].items() for k, pair in fields.items()}

    trace, initial = folder / "forward_match.json", folder / "initial_submission.json"
    if trace.is_file() and initial.is_file():
        match = _read(trace)
        if (match.get("submission_sha256") == sha256((folder / "submission.json").read_bytes()).hexdigest()
                and match.get("initial_sha256") == sha256(initial.read_bytes()).hexdigest()):
            first = _read(initial)
            if (first["level"], first["seed"]) != (meta["level"], meta["seed"]):
                raise ValueError("The first fit belongs to a different calibration.")
            append("First fit", values(first))
    append("Final fit", values(sub))
    return stages


def publish(folder, *, truth=None, budget_used=None, output=None, team=None, seconds=None):
    """Write a standalone contest JSON first, and a separate PNG for the operator."""
    folder = Path(folder)
    meta = _read(folder / "experiment.json")
    if truth is not None and not is_practice(meta["seed"]):
        raise ValueError("Practice truth cannot be used for a blind seed.")
    path = export(folder, output=output, budget_used=budget_used, team=team, seconds=seconds)
    sub = _read(path)
    # All stages refer to the same frozen parameters. Rendering is output-only.
    from titan_app.solvers.result_chart import draw
    stages = accuracy_stages(folder, meta, sub, truth) if truth is not None else None
    ratios = [pair[1] / prior_sigma(k, meta["nominal"][n])
              for n, fields in sub["estimates"].items() for k, pair in fields.items()]
    target = path.with_name(path.stem + "_histogram.png")
    temp = target.with_name(target.stem + "." + uuid4().hex + ".tmp")
    try:
        draw(temp, sub, stages, np.array(ratios), sha256(path.read_bytes()).hexdigest())
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return path, target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--practice-reference", type=Path, help="Matching saved practice_reference.json")
    parser.add_argument("--budget-used", type=float, help="Full acquisition units actually charged")
    parser.add_argument("--seconds", type=float, help="Measured run duration in seconds")
    parser.add_argument("--team")
    parser.add_argument("--out", type=Path, help="Contest JSON path, defaults to LEVEL_SEED.json in the archive")
    args = parser.parse_args()
    truth = practice_reference(args.folder, args.practice_reference) if args.practice_reference else None
    paths = publish(args.folder, truth=truth, budget_used=args.budget_used,
                    output=args.out, team=args.team, seconds=args.seconds)
    if (args.folder / "review.html").is_file():
        from titan_app.solvers.l1_review import build
        build(args.folder)
    print(*paths, sep="\n")


if __name__ == "__main__":
    main()
