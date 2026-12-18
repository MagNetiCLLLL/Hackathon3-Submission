"""Level dispatch, public camera acquisition, replay and shared response library."""

import argparse
from dataclasses import dataclass, asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
from threadpoolctl import threadpool_limits

from titan_app.environment import HERE, PROJECT_ROOT
from titan_app.free_preview import publish_fit, publish_frame
from titan_app.resources import configure_resources, wait_for_capacity
from titan_app.solvers import validate_match_method
from titan_app.solvers.l1_protocol import write_json
from titan_app.titan import LEVEL_COUNTS, Commands, Frame, TitanSession

if TYPE_CHECKING:
    from titan_app.free_preview import SolutionPreview


@dataclass
class Solution:
    folder: Path
    frame: Frame | None = None
    submission: dict | None = None
    stopped: bool = False
    preview: "SolutionPreview | None" = None
    match: dict | None = None
    scan_note: str = ""
    comparison: dict | None = None


def open_database(path=None):
    from titan_app.training.response_db import ResponseDB

    path = HERE / "runs" / "response_db" / "calibration.sqlite" if path is None else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = ResponseDB(path)
    pretrained = PROJECT_ROOT / "models" / "responses.npz"
    if pretrained.is_file():
        db.import_npz(pretrained)
    return db


def module(level):
    if level not in LEVEL_COUNTS:
        raise ValueError("Unsupported level.")
    return import_module(f".{level.lower()}_solver", package=__package__)


def plan(level, defaults):
    if level == "L1":
        from titan_app.solvers.l1_protocol import protocol
        return protocol(defaults)
    if level == "L2":
        from titan_app.calibration.calibration_plan import l2_plan
        return l2_plan(defaults)
    if level == "L3":
        from titan_app.solvers.l3_solver import l3_plan
        return l3_plan(defaults)
    raise ValueError("Unsupported level.")


def _record(folder, step, i, frame):
    if frame.commands != step.commands:
        raise RuntimeError(f"Applied camera commands differ at frame {i}.")
    image = frame.shot["image"]
    bounds = []
    for axis in (1, 0):
        a = np.flatnonzero(np.any(image, axis=axis))
        bounds.append((int(a[0]), int(a[-1] + 1)) if a.size else (0, 0))
    (y, h), (x, w) = bounds
    path = folder / f"{i:03}.npz"
    np.savez_compressed(path, image=image[y:h, x:w], origin=[y, x], shape=image.shape)
    record = asdict(step)
    record.update(file=path.name, count=frame.count, pixel_size_m=frame.shot["pixel_size_m"],
                  electrons=frame.shot["electrons"], beam_current_A=frame.shot["beam_current_A"],
                  sha256=sha256(path.read_bytes()).hexdigest())
    return record


def _scan_note(meta):
    events = meta.get("steering_retries", [])
    if not events:
        return ""
    skipped = sum(event["skipped"] for event in events)
    return f"Retries {len(events)-skipped} / Skipped groups {skipped}"


def _capture_series(session, steps, initial, meta, progress, stop, save):
    if meta["level"] == "L3":
        # The legacy v3 writer also needs L3 lens preconditioning and matched drives.
        from titan_app.imaging.l3_recovery import capture_block
        camera = SimpleNamespace(s=session, m=meta, progress=progress, stop=stop, save=save,
                                 offset=0, reserve=0, reduced={}, cleanup=None)
        block = dict(name="Calibration", first=1, count=len(steps))
        for step, frame, fields, _ in capture_block(camera, steps, block):
            yield step, frame, fields
    else:
        from titan_app.solvers.steering_retry import capture
        for step, frame in capture(session, steps, initial, meta, progress, stop, save):
            yield step, frame, {}


def acquire(session, result, progress, stop, on_preview=None, *, budget=None):
    """Collect an immutable series without opening a second session or querying labels."""
    folder = result.folder
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "experiment.json"
    if path.exists() or any(folder.glob("*.npz")):
        raise FileExistsError(f"Refusing to replace an experiment in {folder}")
    info = session.info()
    level, seed = info["level"], info["seed"]
    initial = Commands.from_state(session.column.state())
    steps = plan(level, initial)
    before = session.counter
    before.require(len(steps))
    limit = min((n for n in (budget, before.limit) if n is not None), default=None)
    if limit is not None and before.used + len(steps) > limit:
        raise ValueError(f"Plan requires {len(steps)} frames, budget {limit}, used {before.used}.")
    meta = dict(version=3, level=level, seed=seed, start=before.used, limit=limit,
                nominal=session.column.nominal(), hidden=session.column.hidden_parameters(),
                planned=len(steps), frames=[], acquisitions=before.used, complete=False)
    write_json(path, meta)
    series = _capture_series(session, steps, initial, meta, progress, stop, lambda: write_json(path, meta))
    for i, (step, frame, fields) in enumerate(series, 1):
        result.frame = frame
        if on_preview is not None:
            publish_frame(on_preview, frame)
        meta["frames"].append(_record(folder, step, i, frame) | fields)
        meta.update(acquisitions=frame.count, complete=i == meta["planned"])
        write_json(path, meta)
    if meta.get("steering_retries"):
        result.scan_note = _scan_note(meta)
        meta["requested"] = len(steps)
        if not any(f["group"] not in ("baseline", "holdout") for f in meta["frames"]):
            result.scan_note = "Scan finished without usable calibration pairs. Estimates unchanged."
            meta["no_fit"] = True
        # The final group may have been skipped after the last retained image.
        meta["complete"] = bool(meta["frames"]) and len(meta["frames"]) == meta["planned"]
        write_json(path, meta)
    progress(len(steps), len(steps), "Camera series saved")
    used = getattr(session, "budget_used", None)
    if type(used) in (int, float) and session.counter.used == meta["acquisitions"]:
        meta["budget_used"] = used
        write_json(path, meta)
    return meta


def replay(folder, *, team="Titan calibration", progress=None, stop=None, on_preview=None, checkpoint=None):
    configure_resources()
    folder = Path(folder)
    meta = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
    if meta.get("no_fit"):
        return None
    if not meta.get("complete"):
        raise ValueError("Incomplete series. Already captured frames are preserved.")
    level = meta["level"]
    stop = stop or Event()
    if stop.is_set():
        raise InterruptedError("Fit stopped.")
    wait_for_capacity(stop, progress)
    with threadpool_limits(limits=1, user_api="blas"):
        if level == "L3" and meta.get("solver") == "standalone":
            from titan_app.solvers import standalone_l3
            submission = standalone_l3.replay(folder, team=team, progress=progress, stop=stop)
        else:
            with open_database() as db:
                submission = module(level).fit(folder, team=team, progress=progress, stop=stop, db=db)
    if submission is None:
        return None
    if checkpoint is not None:
        checkpoint(submission["estimates"], stage="Calibrated fit")
    if on_preview is not None:
        calibrated = level == "L3" and meta.get("version") == 4
        publish_fit(on_preview, submission["estimates"], stage="Calibrated fit" if calibrated else "Fit")
    from titan_app.solvers.l1_review import build
    build(folder)
    return submission


def _restore_view(session, commands, directions, count):
    """Restore the photographed lens branches and all public controls without a camera call."""
    if session.refresh_counter().used != count:
        raise RuntimeError("The challenge count changed during local refinement.")
    column = session.column
    for name, value in commands.lenses.items():
        session.move_lens(name, 0. if directions[name] > 0 else 2.)
        session.move_lens(name, value)
    for name, xy in commands.deflectors.items():
        column.set_deflector(name, *xy)
    column.set_specimen(commands.specimen)
    column.set_ht_offset(commands.ht_volts)
    state = Commands.from_state(column.state(), commands.exposure_ms, commands.binning)
    if state != commands or session.refresh_counter().used != count:
        raise RuntimeError("Could not restore the reference view without changing the acquisition count.")


def _compare_all(result, stop, progress, on_preview):
    """Replay the saved series after the fit is frozen. A cancelled review keeps that fit."""
    from titan_app.solvers.baseline_compare import compare
    from titan_app.solvers.l1_review import build

    preview = result.preview
    if on_preview is not None:
        # The last matching trial might have been rejected. Show the accepted pair while replaying.
        publish_frame(on_preview, preview.simulation, count=preview.simulations,
                      reference=(preview.challenge.count, preview.challenge.shot),
                      estimates=result.submission["estimates"], noise_seed=preview.noise_seed)
    report = compare(result.folder, stop=stop, progress=progress)
    result.preview = replace(preview, simulations=preview.simulations + report["simulations"])
    result.comparison = {key: report[key] for key in ("n_frames", "compared", "mean_loss", "simulations")}
    build(result.folder)


def run_solver(session, folder, *, progress, stop, team="Titan calibration", l3_limit=3000, l3_rounds=None,
               l3_compact=False, l3_refine_c2=False, match_view=None, on_preview=None,
               fixed_schedule=None, auto_exposure=False, l3_adaptive=False, l3_projector_scan=False,
               l3_compare_all=False, method="baseline", checkpoint=None, l3_sampling=None, l3_standalone=None):
    """Find & match freezes acquisition after calibration. Its rounds run locally.

    L3 defaults to the standalone entry. Its result is previewed without
    further optimization. Explicit legacy scan and refinement options retain
    their original meaning. Optional L3 comparisons replay the series with the final
    parameters and leave the camera counter unchanged, even if interrupted.
    Camera-only studies without a match view retain their explicit acquisition
    options. A fixed schedule reproduces a previously specified experiment.
    """
    result = Solution(Path(folder))
    try:
        configure_resources()
        wait_for_capacity(stop, progress, reserve=512 * 1024**2)
        info = session.info()
        validate_match_method(method, info["level"] if match_view is not None else None)
        if l3_compare_all and (info["level"] != "L3" or match_view is None):
            raise ValueError("Comparing every frame requires an L3 reference view.")
        legacy = (l3_compact or l3_refine_c2 or fixed_schedule is not None or auto_exposure
                  or l3_adaptive or l3_projector_scan or method != "baseline" or l3_sampling is not None)
        if l3_standalone is None:
            l3_standalone = info["level"] == "L3" and not legacy and l3_rounds is None
        if l3_standalone:
            if info["level"] != "L3" or legacy or l3_rounds not in (None, 0):
                raise ValueError("Standalone requires L3 without legacy scan or local refinement options.")
            l3_rounds = 0
        if l3_rounds is None:
            l3_rounds = 2 if match_view is not None or l3_projector_scan else 0
        if l3_projector_scan and (info["level"] != "L3" or fixed_schedule is not None or l3_rounds < 1):
            raise ValueError("Projector scan requires a live L3 run with at least one adaptive round.")
        if l3_adaptive:
            if info["level"] != "L3" or fixed_schedule is not None:
                raise ValueError("Adaptive requires a live L3 run with no fixed schedule.")
            l3_compact = True
        if match_view is not None:
            if info["level"] == "L3" and (type(l3_rounds) is not int or not 0 <= l3_rounds <= 100):
                raise ValueError("Expected 0 to 100 local rounds.")
            if fixed_schedule is None and (l3_projector_scan or l3_refine_c2):
                raise ValueError("Extra camera scans are unavailable during local matching.")
            reference, directions = match_view
            if ((reference.level, reference.seed) != (info["level"], info["seed"])
                    or not 0 < reference.count <= session.counter.used
                    or directions.keys() != reference.commands.lenses.keys()
                    or any(d not in (-1, 1) for d in directions.values())):
                raise ValueError("A matching camera reference and its lens history are required.")
        if l3_standalone:
            from titan_app.solvers import standalone_l3
            result.submission = standalone_l3.collect(
                session, result, team=team, limit=l3_limit, progress=progress, stop=stop,
                on_preview=on_preview, checkpoint=checkpoint)
            if match_view is None:
                from titan_app.solvers.l1_review import build
                build(result.folder)
        elif info["level"] == "L3":
            from titan_app.solvers.adaptive_l3 import collect
            from titan_app.imaging.image_series import Camera
            sampling = "native" if fixed_schedule is not None or l3_refine_c2 else l3_sampling or "selective"
            camera = Camera(session, result.folder, cap=l3_limit, progress=progress, stop=stop,
                            on_preview=on_preview, sampling=sampling, checkpoint=checkpoint)
            if l3_compact:
                camera.m.update(compact=True, refit_only=True, reduced_drive=True)
            if l3_adaptive:
                camera.m["adaptive"] = True
            if l3_projector_scan:
                camera.m.update(projector_scan=True, refit_only=True)
            if l3_refine_c2:
                camera.m["refine_c2"] = True
            if auto_exposure:
                if fixed_schedule is not None:
                    raise ValueError("A fixed comparison must preserve every recorded exposure.")
                camera.m["auto_exposure"] = True
            try:
                if fixed_schedule is None:
                    camera_rounds = 0 if match_view is not None else l3_rounds
                    result.submission = collect(camera, team, rounds=camera_rounds, per_round=8 if l3_compact else 10)
                else:
                    from titan_app.experiments.resolution_trial import repeat_schedule
                    repeat_schedule(camera, fixed_schedule)
                    result.submission = replay(folder, team=team, progress=progress, stop=stop, on_preview=on_preview,
                                               checkpoint=checkpoint)
            finally:
                result.frame = getattr(camera, "last", None)
            result.scan_note = _scan_note(camera.m)
            if result.submission is None:
                result.scan_note = "Scan finished without usable calibration data. Estimates unchanged."
                return result
        else:
            meta = acquire(session, result, progress, stop, on_preview=on_preview)
            if meta.get("no_fit"):
                return result
            result.submission = replay(folder, team=team, progress=progress, stop=stop, on_preview=on_preview,
                                       checkpoint=checkpoint)
        if match_view is not None:
            from titan_app.solvers.forward_match import refine
            from titan_app.solvers.l1_review import build

            count = result.submission["acquisitions"]
            if session.refresh_counter().used != count:
                raise RuntimeError("The challenge count changed before local matching.")
            local_options = {"method": method} if method != "baseline" else {}
            if checkpoint is not None:
                local_options["checkpoint"] = checkpoint
            with threadpool_limits(limits=1, user_api="blas"):
                result.submission, result.preview, result.match = refine(
                    result.folder, result.submission, reference, directions, progress=progress, stop=stop,
                    on_preview=on_preview, rounds=l3_rounds if info["level"] == "L3" else 2, **local_options)
            if checkpoint is not None:
                checkpoint(result.submission["estimates"], stage="Final fit")
            build(result.folder)
            if stop.is_set():
                raise InterruptedError("Stopped before applying the fit.")
            _restore_view(session, reference.commands, directions, count)
            if l3_compare_all:
                try:
                    _compare_all(result, stop, progress, on_preview)
                except InterruptedError:
                    result.scan_note = f"Comparison stopped. Fit retained. {result.scan_note}".strip()
                except Exception as exc:
                    result.scan_note = f"Comparison failed. Fit retained. {exc} {result.scan_note}".strip()
                if session.refresh_counter().used != count:
                    raise RuntimeError("The challenge count changed during Free Control comparison.")
    except InterruptedError:
        result.stopped = True
    except Exception as exc:
        exc.frame = result.frame
        raise
    return result


def log(done, total, message):
    if done in (0, total, total - 1) or done % 15 == 0:
        print(f"{done}/{total}  {message}", flush=True)


def _report_cli(folder, submission, session=None):
    """Keep ground truth outside the fit. Offline fits use uncertainty when labels are absent."""
    from titan_app.solvers.results import publish
    from titan_app.solvers.competition import MissingBudget
    from titan_app.solvers.l1_review import build
    from titan_app.titan import is_practice

    if not submission:
        print("No usable calibration data.", flush=True)
        return
    truth = None
    if session is not None and is_practice(submission["seed"]):
        try:
            truth = session.column.truth()
        except (PermissionError, RuntimeError, ValueError, OSError) as exc:
            print(f"Practice reference unavailable. Showing uncertainty. {exc}", flush=True)
    try:
        outputs = publish(folder, truth=truth, budget_used=session.budget_used if session else None,
                          seconds=session.elapsed_seconds if session else None)
    except MissingBudget as exc:
        print(f"Fit retained in {folder}. Competition export unavailable. {exc}", flush=True)
        return
    print(*outputs, sep="\n", flush=True)
    build(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for action in ("run", "capture"):
        p = modes.add_parser(action)
        p.add_argument("--level", choices=LEVEL_COUNTS, required=True)
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--team", default="Titan calibration")
        if action == "run":
            p.add_argument("--refine-c2", action="store_true", help="Refine C2 aperture height after the L3 fit.")
            p.add_argument("--solver", choices=("standalone", "legacy"),
                           help="L3 defaults to standalone. --refine-c2 selects the legacy protocol.")
    fit = modes.add_parser("fit")
    fit.add_argument("folder", type=Path)
    fit.add_argument("--team", default="Titan calibration")
    args = parser.parse_args()
    if args.mode == "run" and args.refine_c2 and args.level != "L3":
        parser.error("--refine-c2 is only available for L3.")
    if args.mode == "run" and args.solver == "standalone" and (args.level != "L3" or args.refine_c2):
        parser.error("--solver standalone requires L3 without --refine-c2.")
    if not args.team.strip():
        parser.error("A team name is required.")
    if args.mode == "fit":
        folder = args.folder
    else:
        if args.seed < 0:
            parser.error("Seed must be nonnegative.")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        folder = HERE / "runs" / "solutions" / args.level / f"s{args.seed}_{stamp}"
        print(folder, flush=True)
        s = TitanSession()
        try:
            s.open(args.seed, args.level)
            if args.level == "L3":
                if args.mode == "run" and args.solver != "legacy" and not args.refine_c2:
                    result = run_solver(s, folder, progress=log, stop=Event(), team=args.team)
                    _report_cli(folder, result.submission, s)
                    return
                from titan_app.solvers.adaptive_l3 import capture, collect
                from titan_app.imaging.image_series import Camera
                camera = Camera(s, folder, progress=log, sampling="selective")
                if args.mode == "capture":
                    capture(camera)
                else:
                    if args.refine_c2:
                        camera.m["refine_c2"] = True
                    submission = collect(camera, args.team, rounds=0)
                    _report_cli(folder, submission, s)
                if note := _scan_note(camera.m):
                    print(note, flush=True)
                return
            result = Solution(folder)
            meta = acquire(s, result, log, Event())
            if result.scan_note:
                print(result.scan_note, flush=True)
            if meta.get("no_fit"):
                return
            if args.mode == "run":
                submission = replay(folder, progress=log, team=args.team)
                _report_cli(folder, submission, s)
        finally:
            s.close()
        return
    submission = replay(folder, progress=log, team=args.team)
    _report_cli(folder, submission)


if __name__ == "__main__":
    main()
