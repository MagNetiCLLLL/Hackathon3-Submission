"""Run the submission entry's L3 workflow on an already-open Titan session."""

from contextlib import contextmanager
from dataclasses import replace
import json
from math import isfinite
from pathlib import Path
import sys
import tempfile

from titan_app.environment import PROJECT_ROOT, configure
from titan_app.free_preview import publish_fit, publish_frame
from titan_app.imaging.image_series import remove_duplicate
from titan_app.resources import wait_for_capacity
from titan_app.titan import Commands


@contextmanager
def _runtime():
    # Both clients use the same solver_core package, including lazy imports
    # during fitting and offline replay. The desktop uses qualified imports.
    configure(limit_resources=False)
    root = str(PROJECT_ROOT)
    sys.path.insert(0, root)
    try:
        import solver
        if Path(solver.__file__).resolve() != PROJECT_ROOT / "solver.py":
            raise ImportError("Expected the repository's solver.py beside the desktop directory.")
        yield solver
    finally:
        sys.path.remove(root)


class _LiveSession:
    """Keep the desktop's counter, cancellation, previews and applied controls."""

    def __init__(self, session, result, stop, progress, on_preview, budget):
        self.session = session
        self.column, self.info, self.move_lens = session.column, session.info, session.move_lens
        self.result, self.stop, self.progress = result, stop, progress
        self.on_preview = on_preview
        self._budget = budget
        self.temp = Path(tempfile.gettempdir()) / "tem_twin_column"

    @property
    def counter(self):
        return self.session.counter

    @property
    def seconds_left(self):
        guard = self.session.run_guard
        return guard.seconds_left if guard is not None else float("inf")

    @property
    def budget(self):
        guard = self.session.run_guard
        return guard.budget if guard is not None else self._budget

    @property
    def used(self):
        used = self.session.budget_used
        if used is None and not self.counter.used:
            return 0.
        if used is None or not isfinite(used) or used < 0:
            raise ValueError("Unknown cumulative acquisition cost.")
        return used

    def apply_commands(self, commands):
        self.session.apply_commands(Commands(**vars(commands)))

    def acquire(self, commands):
        wait_for_capacity(self.stop, self.progress, reserve=256 * 1024**2)
        self.existing = set(self.temp.glob("column_*.npy"))
        frame = self.session.acquire(Commands(**vars(commands)))
        if frame is None:
            return None
        # The submission camera accounts for a paid missing image and rolls
        # back the pair. Do not send a missing frame to the preview widget.
        if frame.shot is None:
            frame = replace(frame, shot={})
        if frame.shot.get("image") is not None:
            self.result.frame = frame
            if self.on_preview is not None:
                publish_frame(self.on_preview, frame)
        # The ZIP has its own dataclass. Convert the readback, not the request,
        # so Camera still catches any setting the column failed to apply.
        return replace(frame, commands=type(commands)(**vars(frame.commands)))


def collect(session, result, *, team, limit, progress, stop, on_preview, checkpoint):
    """Bind the desktop camera and input limits to the shared solver.py."""
    def report(fit, stage="Joint fit"):
        if checkpoint is not None:
            checkpoint(fit["estimates"], stage=stage)
        if on_preview is not None:
            publish_fit(on_preview, fit["estimates"], stage=stage)

    with _runtime() as entry:
        from solver_core.image_series import Camera

        live = _LiveSession(session, result, stop, progress, on_preview, entry.BUDGET)
        camera = Camera(live, result.folder, cap=limit, progress=progress, stop=stop)
        camera.m.update(solver="standalone", compact=True, reduced_drive=True, refit_only=True, p2_axial="auto")
        frames = entry.total_allowance(camera.defaults, camera.m, live.budget - live.used)
        if not frames:
            raise ValueError("Insufficient remaining budget for Standalone L3.")
        camera.cap = min(camera.cap, live.counter.used + frames)
        camera.m["limit"] = camera.cap
        camera.cleanup = lambda image: remove_duplicate(live.temp, camera, image, live.existing)
        try:
            fit = entry.run_camera(camera, team, report)
        except entry.LimitReached as exc:
            result.scan_note = str(exc)
            raise InterruptedError(str(exc)) from exc
        finally:
            if session.budget_used is not None:
                camera.m["budget_used"] = session.budget_used
                camera.save()
        report(fit, "Calibrated fit")
        diagnostics = result.folder / "diagnostics.json"
        if diagnostics.is_file():
            from titan_app.solvers.l1_review import pupil_summary
            summary = pupil_summary(camera.m, json.loads(diagnostics.read_bytes()))
            result.scan_note = summary[0] if summary else "Open-pupil block skipped"
        return fit


def replay(folder, *, team, progress, stop):
    """Replay adaptive blocks with the same priors and calibration as acquisition."""
    with _runtime() as entry, entry.fresh_database() as db:
        from solver_core.l3_solver import fit
        return fit(folder, team=team, progress=progress, stop=stop, db=db)
