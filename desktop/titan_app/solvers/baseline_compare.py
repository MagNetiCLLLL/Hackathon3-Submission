"""Replay every saved calibration setting with one frozen Free Control fit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from PySide6.QtGui import QImage
from threadpoolctl import threadpool_limits

from titan_app.free_preview import comparison_region
from titan_app.resources import CPU_BUDGET, LIMIT, limited_workers, wait_for_capacity
from titan_app.solvers import l1_review
from titan_app.solvers.forward_match import _target_shot
from titan_app.solvers.forward_render import ForwardRenderer
from titan_app.solvers.l1_evaluate import _unique
from titan_app.solvers.l1_protocol import write_json
from titan_app.titan import MissingImageError


# A separate noise stream from both fitting and confirmation.
NOISE_BASE = 9128300
RESERVE = 512 * 1024**2


def _preview(path, a, b):
    """Use the same count scale and pixel coordinates as the calibration review."""
    image = np.concatenate(l1_review._count_panels(a, b), axis=1)
    h, w = image.shape
    bitmap = QImage(image.data, w, h, image.strides[0], QImage.Format_Grayscale8)
    if not bitmap.scaled(1152, 384).save(str(path), "PNG"):
        raise OSError(f"Could not save {path}.")


def _centroid(image, total):
    return np.array([image.sum(axis=i, dtype=float) @ (np.arange(image.shape[0]) + .5)
                     for i in (0, 1)]) / total


def _pixel_errors(a, b):
    """Exact native count SSE and L1, using one bounded strip at a time."""
    sse = l1 = 0
    for j in range(0, a.shape[0], 128):
        delta = np.subtract(a[j:j+128], b[j:j+128], dtype=np.int64)
        np.abs(delta, out=delta)
        subtotal = int(delta.sum())
        l1 += subtotal
        # One uint32 residual squared fits in uint64. Its sum can be larger.
        squares = delta.view(np.uint64)
        np.square(squares, out=squares)
        if subtotal < 2**32:
            sse += int(squares.sum())
        else:
            sse += (int((squares >> 32).sum()) << 32) + int((squares & 0xffffffff).sum())
    return sse, l1


def _measure(ref, sim, output, index):
    """Save lossless simulated counts and compare without translation or rotation."""
    missing = sim is None
    if missing:
        sim = np.zeros_like(ref)  # Empty panel only. No invented detector data on disk.
    if ref.dtype != np.uint32 or sim.dtype != np.uint32 or sim.shape != ref.shape:
        raise ValueError(f"Free Control sensor mismatch at frame {index}.")
    y, x, width = comparison_region(ref, sim)
    window = np.s_[y:y+width, x:x+width]
    a, b = ref[window], sim[window]
    na, nb = int(a.sum()), int(b.sum())
    stem = output / f"{index:03}"
    _preview(stem.with_suffix(".png"), a, b)
    result = dict(region=[y, x, width], reference_counts=na, simulation_counts=nb,
                  status="ok", loss=None, centroid_shift_px=None, l1_counts=None)
    if not missing:
        path = stem.with_suffix(".npz")
        np.savez_compressed(path, image=b, origin=[y, x], shape=sim.shape)
        result["simulation_sha256"] = sha256(path.read_bytes()).hexdigest()
    if not na or not nb:
        result["status"] = ("No simulation" if missing else
                            "Empty reference" if not na else "Empty simulation")
        return result
    # The shared window encloses every nonzero pixel in either detector image.
    result["loss"], result["l1_counts"] = _pixel_errors(a, b)
    result["centroid_shift_px"] = float(np.linalg.norm(_centroid(a, na) - _centroid(b, nb)))
    return result


def _one(renderer, folder, output, estimates, i):
    record = renderer.meta["frames"][i-1]
    reference = _target_shot(folder, renderer.meta, i)["image"]
    cmd, directions = renderer.settings(i)
    noise = NOISE_BASE + i
    try:
        frame = renderer.render_commands(cmd, directions, estimates, noise)
    except MissingImageError:
        frame = None
    except ValueError as exc:
        if str(exc) != "zero-size array to reduction operation maximum which has no identity":
            raise
        frame = None
    if frame is not None and (frame.commands != cmd or frame.seed is not None):
        raise ValueError(f"Local settings differ at frame {i}.")
    image = None if frame is None else frame.shot.get("image")
    if image is not None and not image.size:
        image = None
    item = _measure(reference, image, output, i)
    return dict(item, index=i, count=record["count"], group=record["group"], mode=record["mode"],
                branch=record.get("branch", 0), sign=record.get("sign", 0), specimen=cmd.specimen,
                noise_seed=noise, directions=directions, reference_sha256=record["sha256"],
                preview=f"baseline_pairs/{output.name}/{i:03}.png")


def _init_worker(meta, folder, output, estimates, threads):
    """Each child has an isolated Free Control column. Pixels stay in its process."""
    global _worker_args
    os.environ["NUMBA_NUM_THREADS"] = str(threads)
    _worker_args = ForwardRenderer(meta), folder, output, estimates


def _worker(index):
    with threadpool_limits(limits=1, user_api="blas"):
        return _one(*_worker_args, index)


def _series(meta, folder, output, estimates, workers, stop, progress, *, start=1):
    total = len(meta["frames"])

    def ready(i):
        wait_for_capacity(stop, progress, reserve=RESERVE * workers)
        if progress:
            progress(i-1, total, f"Free Control comparison / shot #{meta['frames'][i-1]['count']}")
        if stop is not None and stop.is_set():
            raise InterruptedError("Stopped before rendering the next comparison.")

    if workers == 1:
        renderer = ForwardRenderer(meta)
        try:
            with threadpool_limits(limits=1, user_api="blas"):
                for i in range(start, total + 1):
                    ready(i)
                    yield _one(renderer, folder, output, estimates, i)
        finally:
            renderer.close()
        return
    # Keep at most one outstanding image per worker. Stop does not leave a long queue.
    # Honour a smaller parent thread budget when replaying concurrent cohorts.
    threads = min(max(1, CPU_BUDGET // workers), max(1, int(os.environ.get("NUMBA_NUM_THREADS", CPU_BUDGET))))
    args = (meta, folder, output, estimates, threads)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_init_worker,
                             initargs=args) as pool:
        pending = []
        for i in range(start, total + 1):
            if len(pending) == workers:
                yield pending.pop(0).result()
            ready(i)
            pending.append(pool.submit(_worker, i))
        for task in pending:
            yield task.result()


def _write_csv(folder, report):
    path = folder / "baseline_comparison.csv"
    fields = ("index", "count", "group", "mode", "branch", "sign", "specimen", "status",
              "reference_counts", "simulation_counts", "centroid_shift_px", "l1_counts",
              "loss", "metric", "noise_seed", "noise_policy", "preview")
    with path.with_suffix(".csv.tmp").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in report["frames"]:
            writer.writerow(dict(row, metric=report["metric"], noise_policy=report["noise_policy"]))
    path.with_suffix(".csv.tmp").replace(path)


def compare(folder, *, stop=None, progress=None, workers=1):
    """Use the frozen final solution on the entire acquisition series, including held-out images."""
    from titan_app.solvers import baseline_report

    folder = Path(folder).resolve()
    archive = (folder / "experiment.json").read_bytes()
    frozen = (folder / "submission.json").read_bytes()
    meta = json.loads(archive, object_pairs_hook=_unique)
    submission = json.loads(frozen, object_pairs_hook=_unique)
    l1_review.validate_archive(meta, submission)
    total = len(meta["frames"])
    workers = limited_workers(min(workers, total))
    wait_for_capacity(stop, progress, reserve=RESERVE * workers)
    # Keep the previous complete export usable if a run is interrupted.
    pairs = folder / "baseline_pairs"
    pairs.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=pairs) as tmp:
        output = Path(tmp) / uuid4().hex[:12]
        output.mkdir()
        # Only Free Control is repeatable here. Keep completed rows and their
        # native counts. Recreate a smaller pool after the previous one exits.
        rows, reductions = [], []
        while len(rows) < total:
            try:
                rows.extend(_series(meta, folder, output, submission["estimates"], workers,
                                    stop, progress, start=len(rows) + 1))
                break
            except MemoryError:
                if workers == 1:
                    raise
                workers = max(1, workers // 2)
                reductions.append(dict(resume_at=len(rows) + 1, workers=workers))
                if progress:
                    progress(len(rows), total, f"Free Control memory limit / resuming with {workers} workers")
        if stop is not None and stop.is_set():
            raise InterruptedError("Stopped before publishing the comparison.")
        if ((folder / "submission.json").read_bytes() != frozen
                or (folder / "experiment.json").read_bytes() != archive):
            raise ValueError("The calibrated parameters or camera archive changed during comparison.")
        losses = [row["loss"] for row in rows if row["loss"] is not None]
        absolute = [row["l1_counts"] for row in rows if row["l1_counts"] is not None]
        report = dict(version=2, level=meta["level"], seed=meta["seed"], acquisitions=meta["acquisitions"],
                      metric="raw_sse", noise_policy="independent",
                      new_acquisitions=0, n_frames=total, compared=len(losses), simulations=len(rows),
                      mean_loss=float(np.mean(losses)) if losses else None,
                      median_loss=float(np.median(losses)) if losses else None,
                      mean_l1_counts=float(np.mean(absolute)) if absolute else None,
                      submission_sha256=sha256(frozen).hexdigest(), experiment_sha256=sha256(archive).hexdigest(),
                      resource_limits=dict(system_percent=LIMIT, logical_cpus=CPU_BUDGET, workers=workers,
                                           memory_backoff=reductions),
                      frames=rows)
        output.rename(pairs / output.name)
    html = baseline_report.build(folder, report)
    report["html_sha256"] = sha256(html.read_bytes()).hexdigest()
    _write_csv(folder, report)
    write_json(folder / "baseline_comparison.json", report)
    if progress:
        progress(total, total, f"Free Control compared {len(losses)} of {total} calibration images")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Completed calibration directory")
    parser.add_argument("--workers", type=int, default=2, help="Local columns, subject to TITAN_MAX_WORKERS")
    args = parser.parse_args()

    def log(i, n, message):
        if not n or i % 10 == 0 or i == n:
            print(f"{i}/{n}  {message}", flush=True)

    report = compare(args.folder, workers=args.workers, progress=log)
    if (args.folder / "diagnostics.json").is_file():
        l1_review.build(args.folder)
    print(f"Mean SSE {report['mean_loss']} counts². Mean L1 {report['mean_l1_counts']} counts. "
          "No new challenge exposures.")
    print(args.folder / "baseline_comparison.html")


if __name__ == "__main__":
    main()
