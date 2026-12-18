"""Fit model discrepancy for the two-plane C2 wobble.

Training only (no acquisitions):

    python -m titan_app.training.train_c2_bias runs/c2pilot
    python -m titan_app.training.train_c2_bias models/c2_training.json --output runs/rebuilt.json

Each practice directory s<seed> must contain a C2 pilot experiment.json,
its archived count images and an independently obtained teacher.json with
the public practice answers. With --practice-labels, the training command
reads practice labels via the public API instead. The inference path reads only aggregate
coefficients and uncertainty floors. Never provide a seed during live use.
"""

import argparse
from functools import lru_cache
import json
from math import isfinite, sqrt
from pathlib import Path

import numpy as np

from titan_app.environment import HERE


MODEL = HERE / "models" / "c2_bias.json"
_PILOT = (3, 17, 42, 74, 111, 222)
_SPLIT = "split_on_negative"


def _features(mode, c1, a, b, sigma, spread, dx):
    """Represent the relative cut location and relative source blur.

    Keep the fit local to the pilot amplitudes and clip extrapolation near
    the limits of the observed normalized beam sizes.
    """
    if mode not in ("split", "grating"):
        raise ValueError("Unknown C2 calibration measurement.")
    if not all(map(isfinite, (a, b, sigma, spread, dx, c1))) or min(sigma, spread) < 0 or a <= 0:
        raise ValueError("Invalid C2 calibration geometry.")
    if c1 not in (0., 1.25, 1.85):
        return None, ()
    on = c1 != 0.
    if mode == "split":
        if abs(dx - (.084 if on else .564)) > (.004 if on else .02):
            return None, ()
    elif dx != 0. or abs(a - (.222 if on else .210)) > .08:
        return None, ()
    key = "_".join((mode, "on" if on else "off", "negative" if b < 0 else "positive"))
    if key == _SPLIT:
        return key, (1., max(.44, min(.74, dx / a)), min(.105, sigma / a))
    return key, (1.,)


@lru_cache(maxsize=1)
def _load():
    data = json.loads(MODEL.read_bytes())
    if data.get("version") != 1:
        raise ValueError("Incompatible C2 calibration model.")
    return data


def correction(mode, c1, a, b, sigma, spread, dx, *, exclude=None):
    """Return (fraction to add to the physical prediction, extra 1-sigma floor).

    Use the full model by default. The exclude keyword is for offline
    leave-one-column-out evaluation of a pilot run only.
    """
    key, features = _features(mode, c1, a, b, sigma, spread, dx)
    if key is None:
        return 0., .002
    data = _load()
    if exclude is None:
        model = data["model"]
    else:
        model = data["folds"][str(exclude)]["model"]
    entry = model[key]
    return _apply(entry, features), entry["floor"]


def _apply(entry, features):
    return sum(x * w for x, w in zip(features, entry["coefficients"], strict=True))


def _observations(folder, seed, *, practice_labels=False):
    """Generate teacher residuals from official practice labels only."""
    from dataclasses import replace

    from titan_app.calibration import c2_grating
    from titan_app.calibration.c2_focus import STEER, command
    from titan_app.calibration.c2_joint import split
    from titan_app.calibration.calibration_optics import Optics
    from titan_app.calibration.calibration_plan import C1
    from titan_app.imaging.image_reduction import _cmd, load_crop

    m = json.loads((folder / "experiment.json").read_bytes())
    if not (m["level"] == "L3" and m["seed"] == seed and 0 <= seed < 1000 and m["complete"]):
        raise ValueError(f"Expected a complete L3 practice series at {folder}.")
    if practice_labels:
        from titan_app.titan import TitanSession
        session = TitanSession()
        try:
            session.open(seed, "L3")
            labels = session.column.truth()
            if session.refresh_counter().used:
                raise RuntimeError("Unexpected camera call during offline training.")
        finally:
            session.close()
    else:
        labels = json.loads((folder / "teacher.json").read_bytes())
    start, end = 0, len(m["frames"])
    if m.get("offline_c2_fold") == seed and m.get("offline_only"):
        # In a restored development archive, use the original pilot session
        # only. The later projection and mirrored controls were independent.
        _, start, end = m["session_offsets"]
    model = Optics(m["nominal"])
    model.rs.rtol = 1.e-10
    unit = model.predict(command(_cmd(m["frames"][0]), shift=.1), labels, 0)[0] / .1
    reference = None
    for index, frame in enumerate(m["frames"][start:end], start+1):
        mode = frame["mode"]
        if frame["group"] != "c2_refine" or mode not in ("grating", "split", "open"):
            continue
        cmd, branch = _cmd(frame), frame["branch"]
        image, origin, shape = load_crop(folder, frame, index)
        counts = int(image.sum())
        if (not counts or np.any(origin <= 0) or np.any(origin + image.shape >= shape)
                or image.max() >= np.iinfo(np.uint32).max):
            raise ValueError("Bad pilot image.")
        if mode == "open":
            reference = (cmd, branch, counts)
            continue
        if mode == "grating":
            if not reference or reference[:2] != (replace(cmd, specimen=False), branch):
                raise ValueError("Expected a matched open reference.")
            n = reference[2]
            y = counts / n
            variance = y * (1. - y) / min(n, 1.e6) + y * (1. + y) / n
            plane = model.scope.sample.z
            reference = None
        else:
            split_index = int(shape[1] // 2 - origin[1])
            if not 0 < split_index < image.shape[1]:
                raise ValueError("Unresolved pilot split.")
            y = int(image[:, split_index:].sum()) / counts
            variance = y * (1. - y) * (1.e-6 + 1. / counts)
            plane = model.plane[0][0]
        dx = unit * cmd.deflectors[STEER][0]
        centred = replace(cmd, deflectors=dict.fromkeys(cmd.deflectors, (0., 0.)))
        terms = c2_grating.radial(model, centred, labels, branch, plane, chromatic=True)
        key, features = _features(mode, cmd.lenses[C1], *terms, dx)
        if key is None:
            raise ValueError("Pilot drive outside the calibration range.")
        baseline = c2_grating.transmission(*terms) if mode == "grating" else split(*terms, dx)
        yield seed, key, features, y - baseline, variance


def _fit(rows):
    model = {}
    for key in sorted({r[1] for r in rows}):
        group = [r for r in rows if r[1] == key]
        design = np.array([r[2] for r in group])
        y = np.array([r[3] for r in group])
        noise = np.array([r[4] for r in group])
        coeff, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        if rank != len(coeff) or len(y) <= rank:
            raise ValueError("Insufficient pilot diversity.")
        # Unresolved systematic offsets are left at zero. Remove shot
        # variance before adding the residual floor to fresh camera data.
        if len(coeff) == 1 and abs(coeff[0]) < 2. * np.sqrt(noise.sum()) / len(y):
            coeff[0] = 0.
        residual = y - design @ coeff
        excess = (residual @ residual) / (len(y) - rank) - noise.mean()
        floor = max(.00015 if "_on_" in key else .00030, sqrt(max(0., excess)))
        model[key] = dict(count=len(y), coefficients=coeff.tolist(), floor=floor)
    return model


def _metrics(records):
    return dict(count=len(records),
                rmse_raw=float(np.sqrt(np.mean([r[0] ** 2 for r in records]))),
                rmse_corrected=float(np.sqrt(np.mean([r[1] ** 2 for r in records]))))


_COLUMNS = ["seed", "response", "features", "observed_minus_predicted", "variance"]


def train(root, *, practice_labels=False, export=None):
    """Refit from six raw pilot series or the portable derived response table."""
    root = Path(root)
    if root.is_file():
        if practice_labels or export is not None:
            raise ValueError("Label lookup and table export require the original pilot directories.")
        table = json.loads(root.read_bytes())
        if table.get("version") != 1 or table.get("columns") != _COLUMNS:
            raise ValueError("Invalid C2 response table.")
        rows = table["rows"]
    else:
        rows = [r for seed in _PILOT for r in _observations(root / f"s{seed}", seed, practice_labels=practice_labels)]
    if {r[0] for r in rows} != set(_PILOT):
        raise ValueError("The response table must contain exactly the six development columns.")
    for _, key, features, y, variance in rows:
        width = 3 if key == _SPLIT else 1
        if (len(features) != width or features[0] != 1. or variance < 0.
                or not all(map(isfinite, (*features, y, variance)))):
            raise ValueError("Invalid response in the C2 calibration table.")
    folds, pooled = {}, []
    for seed in _PILOT:
        train_rows = [r for r in rows if r[0] != seed]
        model = _fit(train_rows)
        residuals = [(y, y - _apply(model[key], x)) for s, key, x, y, _ in rows if s == seed]
        pooled.extend(residuals)
        folds[str(seed)] = dict(model=model, validation=_metrics(residuals))
    if export is not None:
        table = dict(version=1, columns=_COLUMNS, rows=rows)
        Path(export).write_text(json.dumps(table, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return dict(version=1, training_seeds=_PILOT, units="absolute fraction",
                features={_SPLIT: ["intercept", "dx / a", "sigma / a"], "other": ["intercept"]},
                model=_fit(rows), folds=folds, leave_one_seed_out=_metrics(pooled))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Pilot directory or derived response JSON table.")
    parser.add_argument("--export-table", type=Path, help="Save derived training features without camera images.")
    parser.add_argument("--output", type=Path, default=MODEL)
    parser.add_argument("--practice-labels", action="store_true",
                        help="Use the official practice truth endpoint during offline training only.")
    args = parser.parse_args()
    report = train(args.root, practice_labels=args.practice_labels, export=args.export_table)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report["leave_one_seed_out"])
