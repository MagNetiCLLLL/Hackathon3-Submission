"""Predict L3 condenser scan count rates from one sample-out reference image.

Fit only with completed practice archives. At inference the model reads one
verified pixel crop and the planned controls, never a future image or seed.
"""

from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sqlite3

import numpy as np

from titan_app.environment import HERE
from titan_app.imaging.native_scale import scale_features

MODEL = HERE / "models" / "condenser_rates.npz"


def design_key(steps):
    """Keep drive order, approach direction and specimen. Rates are counts per ms."""
    rows = []
    for frame in steps:
        cmd = {k: v for k, v in frame["commands"].items() if k not in ("exposure_ms", "binning")}
        rows.append([frame["group"], frame["mode"], frame["sign"], frame["branch"], cmd])
    return sha256(json.dumps(rows, sort_keys=True, allow_nan=False).encode()).hexdigest()


def features(raw, exposure_ms):
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        image, o, shape = data["image"], data["origin"], data["shape"]
    if (not image.size or image.dtype != np.uint32 or not np.isfinite(exposure_ms)
            or exposure_ms <= 0 or np.any(o <= 0) or np.any(o + image.shape >= shape)
            or image.max() == np.iinfo(np.uint32).max):
        raise ValueError("Need a fully captured reference.")
    # The training cameras used 2x binning. Sum native counts onto the same
    # grids, anchored at the detector corner. One vector per physical column.
    views = [v for v in scale_features(image, o, shape) if v[0] <= 2048]
    if len(views) != 4 or views[0][1] < 4096:
        raise ValueError("A 2K or 4K open reference with enough counts is required.")
    rate = views[0][1] / exposure_ms
    return np.log([rate, *[v[4] for v in views], *[v[5] for v in views]])


def _regress(x, y, penalty):
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .001)
    z = (x - center) / scale
    w = np.linalg.solve(z.T @ z + penalty * np.eye(x.shape[1]), z.T @ (y - y.mean(axis=0)))
    return dict(center=center, scale=scale, weight=w, intercept=y.mean(axis=0))


def _predict(model, x):
    return ((x - model["center"]) / model["scale"]) @ model["weight"] + model["intercept"]


def train(database, destination):
    """Learn a regularized response for each setting, with one fold per training seed."""
    x, y, seen, design = [], [], set(), None
    with closing(sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for run_id, seed in db.execute("SELECT run_id,seed FROM runs ORDER BY seed"):
            if seed in seen or not 1 <= seed <= 999:
                raise ValueError("Provide a single practice run per training seed.")
            seen.add(seed)
            rows = db.execute("""SELECT frame_index,scan_group,mode,sign,branch,commands_json,sha256,npz
                                  FROM frames WHERE run_id=? AND (frame_index=2 OR frame_index BETWEEN 13 AND 51)
                                  ORDER BY frame_index""", (run_id,)).fetchall()
            if [r[0] for r in rows] != [2, *range(13, 52)]:
                raise ValueError("Incomplete condenser series.")
            cmds, rates = [], []
            for i, group, mode, sign, branch, encoded, digest, raw in rows:
                if sha256(raw).hexdigest() != digest or mode != ("sample_out" if i == 2 else "current"):
                    raise ValueError("Unexpected training image or checksum.")
                cmd = json.loads(encoded)
                cmds.append(dict(group=group, mode=mode, sign=sign, branch=branch, commands=cmd))
                if i == 2:
                    x.append(features(raw, cmd["exposure_ms"]))
                else:
                    with np.load(BytesIO(raw), allow_pickle=False) as d:
                        rates.append(int(d["image"].sum(dtype=np.uint64)) / cmd["exposure_ms"])
            if (design and design != design_key(cmds)) or min(rates) <= 0:
                raise ValueError("Expected consistent controls and positive training counts.")
            design = design_key(cmds)
            y.append(np.log(rates))
    if len(x) < 5:
        raise ValueError("At least five independent practice columns are needed.")
    x, y = np.asarray(x), np.asarray(y)
    # Choose normalization and regularization by leave-one-seed-out validation
    # inside this training set. Compute scaling independently for each fold.
    def loss(option):
        exponent, penalty = option
        z = y - exponent * x[:, :1]
        errors = []
        for j in range(len(x)):
            keep = np.arange(len(x)) != j
            pred = _predict(_regress(x[keep], z[keep], penalty), x[j])
            errors.append(np.abs(np.expm1(pred - z[j])))
        return np.mean(errors)

    exponent, penalty = min(((a, b) for a in (0, 1) for b in (.1, 1, 10, 100, 1000)), key=loss)
    fit = _regress(x, y - exponent * x[:, :1], penalty)
    np.savez_compressed(destination, **fit, design=design, reference_power=exponent, penalty=penalty,
                        training_seeds=sorted(seen), baseline=np.exp(np.median(y, axis=0)))
    return len(seen), float(loss((exponent, penalty)))


def predict(folder, reference, plan, model_file=MODEL):
    """Read the reference only. The plan must be the next 39 condenser settings."""
    if reference["file"] != "002.npz" or reference["mode"] != "sample_out":
        raise ValueError("Missing open reference.")
    raw = (Path(folder) / "002.npz").read_bytes()
    if sha256(raw).hexdigest() != reference["sha256"]:
        raise ValueError("Invalid open reference checksum.")
    x = features(raw, reference["commands"]["exposure_ms"])
    with np.load(model_file, allow_pickle=False) as model:
        if design_key([reference, *plan]) != model["design"].item():
            raise ValueError("Unrecognized condenser scan.")
        rates = np.exp(_predict(model, x) + model["reference_power"].item() * x[0])
    if not np.isfinite(rates).all() or np.any(rates <= 0):
        raise ValueError("Invalid count forecast.")
    return rates


def save_forecast(folder, reference, plan):
    """Save the forecast before the scan. Keep fitted parameters independent of it."""
    from titan_app.solvers.l1_protocol import write_json

    if not MODEL.is_file():
        return
    try:
        rates = predict(folder, reference, plan)
    except ValueError as exc:
        data = dict(status="unavailable", reason=str(exc))
    else:
        data = dict(status="predicted", reference_sha256=reference["sha256"],
                    model_sha256=sha256(MODEL.read_bytes()).hexdigest(),
                    predictions=[dict(frame_index=i, group=step["group"], branch=step["branch"],
                                      counts_per_ms=float(rate), counts=float(rate * step["commands"]["exposure_ms"]))
                                 for i, (step, rate) in enumerate(zip(plan, rates, strict=True), 13)])
    write_json(Path(folder) / "rate_forecast.json", data)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    size, error = train(args.database, args.output)
    print(f"{size} training columns, internal model selection MAPE {error:.2%}")
