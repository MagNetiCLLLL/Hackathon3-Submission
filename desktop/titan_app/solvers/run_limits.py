"""Live budget for a single column session. Only the camera worker writes output."""

from copy import deepcopy
import json
import logging
import math
from pathlib import Path
from threading import Timer
from time import monotonic

from titan_app.resources import CPU_BUDGET, LIMIT
from titan_app.solvers.competition import _labels, cost, prior_sigma
from titan_app.solvers.l1_protocol import write_json
from titan_app.solvers.l1_review import validate_archive


BUDGET = 3000.
TIME_LIMIT_S = 5400.
RESERVE_S = 120.


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


class Guard:
    """Maintain a contest JSON through acquisition, fitting and local matching.

    The timer only signals cancellation. All writes and counter reads remain
    on the worker, so a timeout never races a completed fit with an old one.
    """

    def __init__(self, session, folder, stop, *, team="Titan calibration", output=None,
                 budget=BUDGET, time_limit=TIME_LIMIT_S, start=None, clock=monotonic, info=None):
        self.session, self.folder, self.stop = session, Path(folder), stop
        self.team, self.output = team, Path(output) if output is not None else None
        self.clock = clock
        self.start = start if start is not None else clock() - (session.elapsed_seconds or 0.)
        self.limit = min(TIME_LIMIT_S, time_limit)
        self.budget = min(budget, BUDGET - 1.)
        self.info = info
        self.reason = self.stage = ""
        self._timer = None
        self._deadline = self.start + self.limit
        self._payload = None
        self._history = []
        self._paid_times = []

    def __enter__(self):
        if self.session.run_guard is not None:
            raise RuntimeError("This column already has a run budget.")
        info = self.info if self.info is not None else self.session.info()
        self.observe(info)
        level, seed = info["level"], info["seed"]
        if self.output is None:
            self.output = self.folder / f"{level}_{seed}.json"
        self.output.parent.mkdir(parents=True, exist_ok=True)
        c = self.session.column
        self.meta = dict(level=level, seed=seed, nominal=c.nominal(),
                         hidden={n: list(keys) for n, keys in c.hidden_parameters().items()})
        design = {}
        for name, keys in self.meta["hidden"].items():
            nominal = self.meta["nominal"][name]
            design[name] = {k: [0. if k == "hysteresis" else nominal.get(k, 0.),
                                prior_sigma(k, nominal)] for k in keys}
        self.save_fit(design, stage="Public design")
        self._scan_start = self.start + self._payload["seconds"]
        self.session.run_guard = self
        self._arm()
        return self

    def __exit__(self, *exc):
        self.session.run_guard = None
        if self._timer is not None:
            self._timer.cancel()
        if self.stopped or exc[0] is not None:
            self.recover()

    @property
    def reserve(self):
        return min(RESERVE_S, .05 * self.limit)

    @property
    def stopped(self):
        return self.stop.is_set()

    @property
    def seconds_left(self):
        """Time still available to the solver before the submission reserve."""
        return max(0., self._deadline - self.reserve - self.clock())

    def _halt(self, reason):
        if not self.stopped:
            self.reason = reason
            self.stop.set()

    def _arm(self):
        if self._timer is not None:
            self._timer.cancel()
        remaining = self._deadline - self.clock() - self.reserve
        if remaining <= 0:
            self._halt("Time reserved for submission.")
        elif not self.stopped:
            self._timer = Timer(remaining, self._halt, args=("Time reserved for submission.",))
            self._timer.daemon = True
            self._timer.start()

    def observe(self, info):
        """Public server limits can only tighten the local ceilings."""
        if info.get("budget_used") is not None and _finite(info.get("budget")):
            self.budget = min(self.budget, float(info["budget"]))
        previous = self._deadline
        if _finite(info.get("time_limit_s")):
            self.limit = min(self.limit, info["time_limit_s"])
            self._deadline = min(self._deadline, self.start + self.limit)
        if _finite(info.get("time_left_s")):
            self._deadline = min(self._deadline, self.clock() + info["time_left_s"])
        if _finite(info.get("elapsed_s")):
            self._deadline = min(self._deadline, self.clock() + self.limit - info["elapsed_s"])
        if self._timer is not None and self._deadline < previous:
            self._arm()

    def check_charge(self, exposure_ms, binning):
        if self.stopped:
            raise InterruptedError(self.reason or "Stopped.")
        used = self.session.budget_used
        if not _finite(used):
            raise ValueError("Unknown cumulative acquisition cost.")
        if used + cost(exposure_ms / 1000, binning) > self.budget + 1.e-9:
            self._halt("Insufficient full acquisitions for this camera setting.")
        elif self.clock() >= self._deadline - self.reserve:
            self._halt("Time reserved for submission.")
        if self.stopped:
            raise InterruptedError(self.reason)

    def save_fit(self, estimates, *, stage, sigmas=None):
        """Accept only a full parameter vector and positive finite uncertainties."""
        if sigmas is not None:
            estimates = {n: {k: [float(x), float(sigmas[n][k])] for k, x in group.items()}
                         for n, group in estimates.items()}
        labels = _labels(self.meta, estimates)
        payload = dict(team=self.team, level=self.meta["level"], seed=self.meta["seed"],
                       estimates=deepcopy(estimates), identifiability=labels)
        self._write(payload, stage)

    def paid(self):
        """Refresh the counter even on a paid retry or a failed transfer."""
        self._write(self._payload, self.stage, charged=True)

    def allows_block(self, steps):
        """Use this run's observed work rate for optional L3 camera blocks."""
        price = sum(cost(s.commands.exposure_ms / 1000, s.commands.binning) for s in steps)
        if self.stopped or self.session.budget_used + price > self.budget + 1.e-9:
            return False
        now = self.clock()
        time_left = self._deadline - self.reserve - now
        if not self._paid_times:
            return time_left > 0
        elapsed = max(0., now - self._scan_start)
        per_image = elapsed / len(self._paid_times)
        if len(self._paid_times) > 16:
            per_image = max(per_image, (now - self._paid_times[-17]) / 16)
        # Budget twice the recent rate for a slower block, and leave at
        # least half the scan duration to obtain the first complete fit.
        return time_left > 2 * per_image * len(steps) + .5 * elapsed

    def _write(self, payload, stage, *, charged=False):
        used, images = self.session.budget_used, self.session.counter.used
        if not _finite(used):
            raise ValueError("Cannot issue a submission without a known acquisition cost.")
        now = self.clock()
        if self._payload is not None and now >= self._deadline:
            self._halt("Wall time expired. Keeping the last checkpoint.")
            return
        record = dict(images=images, acquisitions=round(used, 3), seconds=round(now-self.start, 1))
        data = dict(payload, **record)
        write_json(self.output, data)
        self.stage, self._payload = stage, data
        if charged:
            self._paid_times.append(now)
            return
        self._history.append(dict(stage=stage, **record))
        if not self.folder.is_dir():
            return
        try:
            write_json(self.folder / "run_limits.json",
                       dict(time_limit_s=self.limit, reserve_s=self.reserve, full_acquisition_cap=self.budget,
                            cpu_cap=CPU_BUDGET, pressure_percent=LIMIT, checkpoints=self._history))
        except OSError as exc:
            logging.warning("Submission saved. Cannot write the timing log: %s", exc)

    def recover(self):
        """Handle cancellation between writing an internal fit and its callback."""
        path = self.folder / "submission.json"
        if (not path.is_file() or self.stage == "Final fit"
                or self.stage.startswith("Confirmed Free Control") or self.session.counter is None):
            return
        try:
            sub = json.loads(path.read_bytes())
            archive = json.loads((self.folder / "experiment.json").read_bytes())
            validate_archive(archive, sub)
            if ((sub["level"], sub["seed"]) == (self.meta["level"], self.meta["seed"])
                    and sub["acquisitions"] == self.session.counter.used
                    and sub["estimates"] != self._payload["estimates"]):
                self.save_fit(sub["estimates"], stage="Recovered fit")
        except (ValueError, KeyError, TypeError, OSError) as exc:
            logging.warning("Keeping the last verified checkpoint: %s", exc)
