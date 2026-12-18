"""Titan L3 entry point for the organiser's column server.

python solver.py --level L3 --seed 7 --url http://127.0.0.1:8790 --out L3_7.json --team "Titan calibration"
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

if __name__ == "__main__":
    # Set before importing numpy or emtwin, including in the local practice mode.
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "2"

from solver_core.public_design import prior_sigma
from solver_core.submission_column import (BUDGET, TIME_LIMIT, ColumnSession, HttpColumn, LimitReached,
                               PracticeColumn, block_cost)


class Submission:
    """Publish a complete file before measuring, then replace it atomically."""

    def __init__(self, session, out, team):
        self.session, self.out, self.team = session, Path(out), team
        self.out.parent.mkdir(exist_ok=True, parents=True)
        self.nominal, self.hidden = session.nominal(), session.hidden_parameters()
        if sum(map(len, self.hidden.values())) != 52:
            raise ValueError("Expected 52 L3 target parameters.")
        self.estimates = {
            name: {key: [float(self.nominal[name].get(key, 0.0)), prior_sigma(key, self.nominal[name])]
                   for key in keys}
            for name, keys in self.hidden.items()
        }
        self.save()
        session.on_charge = self.save

    def save(self, fit=None):
        session = self.session
        estimates = fit["estimates"] if fit is not None else self.estimates
        labels = {}
        for name, keys in self.hidden.items():
            for key in keys:
                value, sd = estimates[name][key]
                if not math.isfinite(value) or not math.isfinite(sd) or sd <= 0:
                    raise ValueError(f"Invalid estimate for {name}.{key}")
                r = sd / prior_sigma(key, self.nominal[name])
                labels[f"{name}.{key}"] = "well" if r < 0.10 else "coarse" if r < 0.50 else "not"
        data = dict(team=self.team, level="L3", seed=session.seed, acquisitions=round(session.used, 3),
                    images=session.counter.used, seconds=round(session.clock() - session.start, 2),
                    estimates=estimates, identifiability=labels)
        tmp = self.out.with_name(f".{self.out.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n", encoding="utf-8")
        # A Windows reader can briefly hold the previous checkpoint open.
        # Retry the rename only, never the command that charged the camera.
        for attempt in range(16):
            try:
                tmp.replace(self.out)
                break
            except PermissionError:
                delay = min(0.01 * 2**attempt, 0.2)
                if attempt == 15 or session.seconds_left <= delay + 0.1:
                    raise
                time.sleep(delay)
        self.estimates = estimates


def frame_allowance(defaults, meta, available):
    """Map a full-acquisition limit to whole Compact blocks. Adaptive shots use binning 1."""
    from solver_core.l3_compact import gun_steps, initial_steps
    from solver_core.image_diffraction import diffraction_steps
    from solver_core.image_radius import radius_steps

    # The gain changes only the drive, so the exact gun block cost is known in advance.
    base = initial_steps(defaults, meta) + gun_steps(defaults, 0.1)
    if block_cost(base) > available + 1e-9:
        return 0
    shots = len(base)
    available -= block_cost(base)
    for block in (diffraction_steps(defaults), radius_steps(defaults)):
        amount = block_cost(block)
        if amount > available + 1e-9:
            return shots
        shots += len(block)
        available -= amount
    return shots + min(32, math.floor(available + 1e-9))


def camera_allowance(defaults, meta, available):
    """Only grant paid retry slack beyond the entire Compact acquisition plan."""
    from solver_core.image_series import MAX_EXTRA

    frames = frame_allowance(defaults, meta, available)
    if frames != 298:
        return frames
    # Reserve the full 32-shot adaptive block and the exact mixed-resolution prefix.
    return frames + max(n for n in range(MAX_EXTRA + 1)
                        if frame_allowance(defaults, meta, available - n) == frames)


def total_allowance(defaults, meta, available):
    """Reserve a complete adaptive round and all paid retries before adding the pupil block."""
    from solver_core.aperture_update import N_OPEN
    from solver_core.image_series import MAX_EXTRA
    full = 298 + MAX_EXTRA
    if camera_allowance(defaults, meta, available - N_OPEN) == full:
        return full + N_OPEN
    return camera_allowance(defaults, meta, available)


def fresh_database():
    from solver_core.response_db import ResponseDB
    db = ResponseDB(":memory:")
    db.import_npz(Path(__file__).resolve().parent / "models" / "responses.npz")
    return db


def run_camera(camera, team, checkpoint):
    """Identical acquisition and fitting path for the HTTP client and the GUI."""
    from solver_core.adaptive_l3 import capture, refine
    from solver_core.aperture_update import N_OPEN, open_steps

    capture(camera)
    if (len(camera.m["frames"]) == 266 and camera.remaining >= N_OPEN + 32
            and getattr(camera.s, "seconds_left", math.inf) >= 600):
        camera.capture(open_steps(camera.defaults), "Open pupil")
        camera.finish()
    return refine(camera, team, rounds=1, per_round=8, database=fresh_database,
                  checkpoint=checkpoint, review=False)


def estimate(session, output, folder, *, p2_axial='auto'):
    from solver_core.image_series import Camera
    from solver_core.column_types import Commands

    options = dict(compact=True, reduced_drive=True, refit_only=True, p2_axial=p2_axial)
    frames = total_allowance(Commands.from_state(session.state()), options, session.budget - session.used)
    if not frames:
        raise LimitReached("budget below the minimum complete Compact design")
    if session.seconds_left < 5:
        raise LimitReached("insufficient time for a measurement series")

    def progress(done, total, label):
        session.is_set()
        if done == 0 or (label.startswith("L3  /") and done % 20 == 0):
            print(f"{session.clock()-session.start:.1f}s  {session.counter.used} images  "
                  f"{session.used:.3f} full acquisitions  {label}", flush=True)

    camera = Camera(session, folder, cap=session.counter.used + frames, progress=progress, stop=session)
    camera.m.update(options)
    result = run_camera(camera, output.team, output.save)
    output.save(result)
    diag = json.loads((Path(folder) / "diagnostics.json").read_bytes())
    anchor = diag.get("upstream", {}).get("aperture_update", {})
    print(f"Fit complete. Pupil update: {anchor.get('accepted', 'not requested')}", flush=True)


def estimate_safely(session, output, folder, *, p2_axial="auto"):
    """Retain the last full answer if poor optics prevent a numerical fit.

    Do not replay a camera request or suppress protocol, accounting, file,
    archive-integrity or command validation errors.
    """
    from numpy.linalg import LinAlgError
    try:
        estimate(session, output, folder, p2_axial=p2_axial)
        return True
    except (LimitReached, TimeoutError, FloatingPointError, LinAlgError,
            OverflowError, ZeroDivisionError, ValueError, RuntimeError) as exc:
        if isinstance(exc, (RuntimeError, ValueError)) and not isinstance(exc, (LimitReached, LinAlgError)):
            known = (
                "Clipped independent reference beam.", "The illumination probe is clipped.",
                "Expected an unclipped all-off open-beam reference.",
                "The drift signal is too small for this prior.",
                "Residuals are not finite in the initial point.",
                "Residuals are not finite in the initial point",
                "array must not contain infs or NaNs",
            )
            fitting = ("Static calibration did not converge.", "Hysteresis did not converge.",
                       "Joint calibration did not converge.", "Invalid fit for ")
            if str(exc) not in known and not str(exc).startswith(fitting):
                raise
        print(f"Retaining the latest complete estimate ({exc}).", file=sys.stderr)
        if session.seconds_left > 0.1:
            output.save()
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--level", required=True, choices=["L3"])
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--url", default="http://127.0.0.1:8790")
    ap.add_argument("--local", action="store_true", help="practice only, requires the official EDMORE checkout")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--team", default="Titan calibration")
    ap.add_argument("--p2-axial", choices=("auto", "off", "on"), default="auto",
                    help="Choose the rank-1 P2 quartet by predicted precision, disable it, or request it if safe.")
    ap.add_argument("--budget", type=float, default=BUDGET)
    ap.add_argument("--time-limit", type=float, default=TIME_LIMIT)
    args = ap.parse_args(argv)
    if not args.team.strip() or args.seed < 0 or (args.local and args.seed >= 1000):
        ap.error("Supply a team and nonnegative seed. --local supports practice seeds 0–999 only.")
    if not (0 <= args.budget <= BUDGET and 0 < args.time_limit <= TIME_LIMIT):
        ap.error("Use a budget in [0, 3000] and a time limit in (0, 5400] seconds.")
    # Load dependencies before starting the clock on the first column request.
    from solver_core import adaptive_l3
    from solver_core import image_series
    from solver_core.public_design import configure_emtwin
    with TemporaryDirectory(prefix="titan-l3-") as folder:
        os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(folder) / "jit"))
        transport = PracticeColumn(args.seed) if args.local else HttpColumn(args.url)
        configure_emtwin()
        session = ColumnSession(transport, args.seed, args.budget, args.time_limit)
        output = Submission(session, args.out or Path(f"L3_{args.seed}.json"), args.team)
        complete = estimate_safely(session, output, folder, p2_axial=args.p2_axial)
        print(f"{session.counter.used} images, {session.used:.3f}/{session.budget:g} full acquisitions, "
              f"{session.clock()-session.start:.2f} s, saved {output.out}", flush=True)
        return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
