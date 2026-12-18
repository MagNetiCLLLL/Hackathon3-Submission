"""Finalize a compact L3 fit, or refine a completed image archive offline.

    python -m titan_app.solvers.l3_finish runs/ref6/s42 runs/refined/s42

The offline path only reads measurements, commands, the fit and public design.
It builds a fresh folder and never imports the source evaluation.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np
from threadpoolctl import threadpool_limits

from titan_app.calibration.calibration_fit import check_stop
from titan_app.calibration.calibration_plan import GUN
from titan_app.solvers.gun_refinement import refine_gun
from titan_app.imaging.image_reduction import read_images
from titan_app.solvers.l1_protocol import write_json
from titan_app.solvers.l1_review import build, validate_archive
from titan_app.training.l3_allocation import apply_intervals


def _refresh_predictions(nominal, rows, comparisons, params, stop, *, precise=False):
    from titan_app.calibration.calibration_optics import Optics

    model = Optics(nominal)
    model.rs.rtol = 1.e-12 if precise else 1.e-10
    for row, entry in zip(rows, comparisons, strict=True):
        if not any(row.cmd.deflectors[GUN]):
            continue
        check_stop(stop)
        predicted = model.predict(row.cmd, params, row.branch)
        predicted += model.energy_correction(row.cmd, params, row.branch)
        entry.update(
            predicted_um=predicted[:2].tolist(),
            predicted_radius_um=float(predicted[2]),
            residual_um=float(np.linalg.norm(predicted[:2] - row.y[:2])),
        )


def finish(folder, archive, *, stop=None, progress=None, force=False):
    # Changes here are deliberately downstream of all acquisition decisions.
    meta, measured, rows, _ = archive
    if not (meta.get("compact") or meta.get("refine_gun") or force):
        return apply_intervals(folder)
    check_stop(stop)
    folder = Path(folder)
    diag = json.loads((folder / "diagnostics.json").read_bytes())
    sub = json.loads((folder / "submission.json").read_bytes())
    validate_archive(meta, sub)
    if len(measured) != len(diag["frames"]) or any(
        (a["index"], a["counts"]) != (b["index"], b["counts"])
        for a, b in zip(measured, diag["frames"], strict=True)
    ):
        raise ValueError("Fit diagnostics do not match the current camera series.")
    if "gun_refinement" in diag:
        if diag["gun_refinement"]["final"] != {k: v[0] for k, v in sub["estimates"][GUN].items()}:
            raise ValueError("Incomplete gun refinement. Replay the image archive.")
        return apply_intervals(folder)
    if progress:
        progress(0, 1, "L3 / separating gun gain and position")
    original = {n: {k: pair[0] for k, pair in values.items()} for n, values in sub["estimates"].items()}
    options = {"precise": True} if diag.get("stages", {}).get("gun_rtol") == 1.e-12 else {}
    params, info = refine_gun(meta["nominal"], rows, original, stop, **options)
    info.update(initial=original[GUN], final=params[GUN])
    if info["accepted"]:
        _refresh_predictions(meta["nominal"], rows, diag["comparisons"], params, stop, **options)
        for field, estimate in params[GUN].items():
            sub["estimates"][GUN][field][0] = estimate
    # The joint-fit covariance includes correlations with the rest of the
    # column. Retain it instead of claiming further precision from reused data.
    diag["gun_refinement"] = info
    check_stop(stop)
    write_json(folder / "diagnostics.json", diag)
    write_json(folder / "submission.json", sub)
    result = apply_intervals(folder)
    if progress:
        progress(1, 1, "L3 / gun refinement and interval calibration complete")
    return result


def offline(source, destination):
    """Apply the final correction to a frozen v4 estimate with no exposures."""
    source, destination = Path(source), Path(destination)
    with threadpool_limits(limits=1, user_api="blas"):
        archive = read_images(source)
        meta = archive[0]
        original = (source / "submission.json").read_bytes()
        validate_archive(meta, json.loads(original))
        destination.mkdir(exist_ok=False, parents=True)
        names = ["experiment.json", "submission.json", "diagnostics.json"]
        names.extend(f["file"] for f in meta["frames"])
        for name in ("prior_initial.json", "prior_reference.json", "prior_drift.json", "policy.json"):
            if (source / name).is_file():
                names.append(name)
        for name in names:
            shutil.copyfile(source / name, destination / name)
        if not meta.get("compact"):
            meta["refine_gun"] = True
        meta["source_fit_sha256"] = sha256(original).hexdigest()
        write_json(destination / "experiment.json", meta)
        result = finish(destination, archive, force=True)
        build(destination)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    sub = offline(args.source, args.destination)
    print(f"Seed {sub['seed']} / {sub['acquisitions']} recorded images / zero new exposures.")
