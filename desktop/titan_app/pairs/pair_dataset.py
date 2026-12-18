"""Generate reproducible, paired BM-Ceta training data using only the local forward model."""

import argparse
import csv
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, replace
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

from titan_app.free_model import FreeModel
from titan_app.resources import limited_workers, wait_for_capacity
from titan_app.titan import Commands, LEVEL_COUNTS
from titan_app.workflows.workflow import digest, write_json


def _make_plan(level, pairs, seed, active, commands, centers, history, scale):
    if level not in LEVEL_COUNTS or pairs < 1 or seed < 0 or not 0 < scale <= 2.5:
        raise ValueError("Choose one level, a positive pair count, a non-negative seed and a valid scale.")
    model = FreeModel()
    design = model.prepare(level)
    model.close()
    from mlm3.column_oracle.score import prior_sigma

    axes = [(name, key) for name, keys in design["hidden"].items() for key in keys]
    if centers is not None and centers.keys() != set(axes):
        raise ValueError("Centers must cover exactly the selected level.")
    labels = [f"{n}.{k}" for n, k in axes]
    if active == "lenses":
        selected = [a for a in axes if design["nominal"][a[0]]["kind"] == "lens"]
    elif active == "all":
        selected = axes
    else:
        selected = [a for a in axes if a in active]
        if set(active) != set(selected):
            raise ValueError("An active parameter is outside the loaded level.")
    if not selected:
        raise ValueError("Select at least one physical parameter.")
    base = np.array([design["nominal"][n].get(k, 0.0) for n, k in axes], dtype=float)
    sigmas = np.array([prior_sigma(k, design["nominal"][n]) for n, k in axes])
    center = base.copy() if centers is None else np.array([centers[a] for a in axes], dtype=float)
    if not np.all(np.isfinite(center)):
        raise ValueError("Invalid center value.")
    active_idx = [axes.index(a) for a in selected]
    # Use a prefix of a scrambled Sobol net. Each component is a normal quantile
    # truncated to the public prior interval. Inactive values never change.
    unit = qmc.Sobol(len(selected), scramble=True, seed=seed).random_base2((pairs - 1).bit_length())[:pairs]
    values = np.tile(center, (pairs + 1, 1))
    for j, ix in enumerate(active_idx):
        lower, upper = base[ix] - 2.5 * sigmas[ix], base[ix] + 2.5 * sigmas[ix]
        if not lower <= center[ix] <= upper:
            raise ValueError(f"{labels[ix]} center is outside the public prior interval.")
        sigma = scale * sigmas[ix]
        lo, hi = ndtr((lower - center[ix]) / sigma), ndtr((upper - center[ix]) / sigma)
        values[1:, ix] = center[ix] + sigma * ndtri(lo + unit[:, j] * (hi - lo))
    commands = replace(commands or design["defaults"], specimen=True)
    active_names = [labels[i] for i in active_idx]
    spec = dict(version=1, level=level, pairs=pairs, sampling_seed=seed, scale=scale,
                sampling="scrambled Sobol, truncated normal, public bounds +/-2.5 prior sigma",
                parameter_names=labels, active=active_names,
                fixed=[s for s in labels if s not in active_names],
                center=center.tolist(), nominal=base.tolist(), prior_sigma=sigmas.tolist(),
                commands=asdict(commands), lens_history=list(history),
                detector="BM-Ceta", pixel_size_m=14e-6 * commands.binning,
                channels=["image_in", "image_out"], challenge_acquisitions=0)
    return json.loads(json.dumps(spec, allow_nan=False)), values


def _commands(spec):
    cmd = spec["commands"]
    return Commands(**(cmd | {"deflectors": {n: tuple(xy) for n, xy in cmd["deflectors"].items()}}))


def _init_worker(spec, folder):
    global _model, _folder, _settings, _axes
    import numba
    from threadpoolctl import threadpool_limits
    # Workers already run concurrently. Avoid a full BLAS or Numba pool in each process.
    threadpool_limits(limits=1, user_api="blas")
    numba.set_num_threads(min(2, numba.get_num_threads()))
    _model = FreeModel()
    _model.prepare(spec["level"], spec["lens_history"])
    _folder = folder
    _axes = [tuple(s.split(".")) for s in spec["parameter_names"]]
    _settings = _commands(spec)


def _render(task, commands=None):
    ident, values, noise = task
    params = dict(zip(_axes, values))
    shots = []
    for inserted, key in zip((True, False), noise):
        command = replace(commands or _settings, specimen=inserted)
        wait_for_capacity(reserve=512 * 1024**2)
        frame = _model.acquire(command, params, noise_seed=int(key))
        if (replace(frame.commands, exposure_ms=command.exposure_ms) != command
                or not np.isclose(frame.commands.exposure_ms, command.exposure_ms, rtol=1e-12, atol=0)):
            raise RuntimeError(f"Command clipping in candidate {ident}.")
        shots.append(frame.shot)
    raw = [s["image"] for s in shots]
    target = _folder / "pairs" / f"{ident}.npz"
    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, image_in=raw[0], image_out=raw[1], parameters=values,
                            noise_seeds=noise, pixel_size_m=shots[0]["pixel_size_m"],
                            exposure_s=shots[0]["exposure_s"], binning=shots[0]["binning"],
                            beam_current_A=[s["beam_current_A"] for s in shots],
                            electrons=[s["electrons"] for s in shots])
    tmp.replace(target)
    return _stats(*raw)


def _stats(*images):
    return [int(x.sum()) for x in images] + [digest(x) for x in images]


def _read_saved(path, values, noise, size):
    with np.load(path, allow_pickle=False) as f:
        if not np.array_equal(f["parameters"], values) or not np.array_equal(f["noise_seeds"], noise):
            raise ValueError(f"Unexpected parameters or noise seeds in {path.name}.")
        images = f["image_in"], f["image_out"]
        if any(x.shape != (size, size) or x.dtype != np.uint32 for x in images):
            raise ValueError(f"Unexpected image type in {path.name}.")
        return _stats(*images)


def generate(level, folder, pairs=256, *, seed=42, workers=2, active="lenses", commands=None,
             centers=None, history=(), scale=1.0, stop=None, progress=None):
    """Produce N candidate pairs plus a separate center reference, resumable by directory."""
    folder = Path(folder).resolve()
    if workers < 1:
        raise ValueError("At least one worker is required.")
    spec, values = _make_plan(level, pairs, seed, active, commands, centers, history, scale)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    existing = {}
    if manifest.exists():
        old = json.loads(manifest.read_text("utf8"))
        if any(old.get(k) != v for k, v in spec.items()):
            raise ValueError("Dataset configuration differs. Choose a new directory.")
        with (folder / "index.csv").open(encoding="utf8", newline="") as f:
            existing = {r["id"]: (r["in_sha256"], r["out_sha256"]) for r in csv.DictReader(f)}
    elif any(folder.iterdir()):
        raise ValueError("Choose an empty output directory.")
    (folder / "pairs").mkdir(exist_ok=True)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 101]))
    noises = rng.integers(0, 2**32, (pairs + 1, 2), dtype=np.uint32)
    splits = np.full(pairs + 1, "train", dtype="U10")
    splits[0] = "reference"
    order = rng.permutation(pairs) + 1
    n = pairs // 10
    splits[order[:n]], splits[order[n:2*n]] = "validation", "test"
    rows = {}
    total = pairs + 1

    def checkpoint(status):
        tmp = folder / "index.tmp"
        with tmp.open("w", newline="", encoding="utf8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "file", "split", "in_counts", "out_counts", "in_sha256", "out_sha256",
                             "noise_in", "noise_out", *spec["parameter_names"]])
            for i in sorted(rows):
                ident = f"{i:06}"
                writer.writerow([ident, f"pairs/{ident}.npz", splits[i], *rows[i], *noises[i], *values[i]])
        tmp.replace(folder / "index.csv")
        write_json(manifest, dict(spec, status=status, saved_pairs=len(rows), simulations=2*len(rows),
                                  split_counts={k: int(sum(splits[i] == k for i in rows))
                                                for k in ("reference", "train", "validation", "test")}))

    tasks = []
    for i in range(total):
        ident = f"{i:06}"
        path = folder / "pairs" / f"{ident}.npz"
        if path.exists():
            rows[i] = _read_saved(path, values[i], noises[i], 4096 // spec["commands"]["binning"])
            if ident in existing and tuple(rows[i][-2:]) != existing[ident]:
                raise ValueError(f"Image checksum failure in {path.name}.")
        else:
            tasks.append((ident, values[i], noises[i]))
    if not tasks:
        checkpoint("complete")
        return folder
    checkpoint("running")
    if progress:
        progress(len(rows), total)
    try:
        workers = limited_workers(min(workers, total))
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                 initializer=_init_worker, initargs=(spec, folder)) as pool:
            pending = {}
            work = iter(tasks)
            while True:
                while len(pending) < workers and not (stop and stop.is_set()):
                    task = next(work, None)
                    if task is None:
                        break
                    pending[pool.submit(_render, task)] = int(task[0])
                if not pending:
                    break
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    i = pending.pop(future)
                    rows[i] = future.result()
                    if progress:
                        progress(len(rows), total)
                if len(rows) // 16 != (len(rows) - len(done)) // 16:
                    checkpoint("running")
    except BaseException:
        checkpoint("incomplete")
        raise
    checkpoint("complete" if len(rows) == total else "stopped")
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", choices=LEVEL_COUNTS, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=256)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--sampling-seed", type=int, default=42)
    parser.add_argument("--active", choices=("lenses", "all"), default="lenses")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--resume", action="store_true", help="Read the exact sampling setup from --out.")
    args = parser.parse_args()
    if len(args.level) != 1:
        parser.error("Choose exactly one level.")
    def report(done, total):
        if done % 16 == 0 or done == total:
            print(f"Local pairs: {done}/{total}", flush=True)
    if args.resume:
        spec = json.loads((args.out / "manifest.json").read_text("utf8"))
        if spec["level"] != args.level[0]:
            parser.error("Select the same level as the saved dataset.")
        axes = [tuple(k.split(".")) for k in spec["parameter_names"]]
        print(generate(spec["level"], args.out, spec["pairs"], seed=spec["sampling_seed"],
                       workers=args.workers, active=[tuple(k.split(".")) for k in spec["active"]],
                       centers=dict(zip(axes, spec["center"])), commands=_commands(spec),
                       history=spec["lens_history"], scale=spec["scale"], progress=report))
    else:
        print(generate(args.level[0], args.out, args.pairs, seed=args.sampling_seed, workers=args.workers,
                       active=args.active, scale=args.scale, progress=report))


if __name__ == "__main__":
    main()
