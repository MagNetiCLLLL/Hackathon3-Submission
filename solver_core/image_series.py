"""Acquire and replay counted L3 images with only commanded settings and image pixels."""

from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from .l1_protocol import write_json
from .l3_solver import l3_plan
from .column_types import Commands
from .submission_column import LimitReached


MAX_BUILD = 100_000
DEFAULT_LIMIT = 3000


def first_steps(defaults, *, reduced_drive=False):
    """Use a longer, fixed exposure for on-axis illumination calibration."""
    from .calibration_plan import DL, COILS

    for s in l3_plan(defaults):
        if reduced_drive and s.group == DL and s.commands.lenses[DL] == 0.75 and s.mode == COILS[1]:
            # Keep both branches matched when retaking a slow high-drive pair.
            coils = s.commands.deflectors | {COILS[1]: (3.5 * s.sign, 0.0)}
            s = replace(s, commands=replace(s.commands, deflectors=coils))
        yield replace(s, commands=replace(s.commands, exposure_ms=20.0)) if s.mode == "current" else s


SCALES = (1., .75, .50, .25)
MAX_EXTRA = 8
EMPTY_MAP = "zero-size array to reduction operation maximum which has no identity"


def scaled(step, scale):
    if scale == 1.:
        return step
    coils = {n: (x * scale, y * scale) for n, (x, y) in step.commands.deflectors.items()}
    return replace(step, commands=replace(step.commands, deflectors=coils))


def _groups(steps):
    """Retake both polarities together. Compact also has single-shot probes."""
    i = 0
    while i < len(steps):
        first = steps[i]
        size = 1
        if (first.sign == 1 and i + 1 < len(steps)
                and steps[i + 1] == replace(scaled(first, -1.), sign=-1)):
            size = 2
        yield steps[i:i+size]
        i += size


class Camera:
    def __init__(self, session, folder, cap=DEFAULT_LIMIT, progress=None, stop=None):
        self.s, self.path = session, Path(folder)
        self.cleanup = None  # Optional callback for an isolated local practice worker only.
        self.offset = 0
        self.reduced = {}
        self.extra = 0
        self.stop, self.progress = stop, progress
        info, c = session.info(), session.counter
        if info["level"] != "L3" or not 1 <= cap <= MAX_BUILD:
            raise ValueError("Expected L3 with a positive limit up to 100,000.")
        self.cap = min(cap, c.limit) if c.limit is not None else cap
        self.defaults = Commands.from_state(session.column.state())
        self.previous = self.defaults, 0
        self.path.mkdir(exist_ok=True, parents=True)
        self.manifest = self.path / "experiment.json"
        if self.manifest.exists() or any(self.path.glob("*.npz")):
            raise FileExistsError("Choose a fresh experiment directory.")
        self.m = dict(
            version=4,
            level="L3",
            seed=info["seed"],
            nominal=session.column.nominal(),
            hidden=session.column.hidden_parameters(),
            start=c.used,
            acquisitions=c.used,
            planned=0,
            limit=self.cap,
            api_limit=c.limit,
            frames=[],
            complete=False,
            rounds=[],
        )
        self.save()

    def save(self):
        write_json(self.manifest, self.m)

    @property
    def remaining(self):
        return max(0, self.cap - self.offset - self.s.counter.used)

    def capture(self, steps, name):
        steps = list(steps)
        m = self.m
        if self.remaining < len(steps):
            raise ValueError(f"{name} needs {len(steps)} frames, only {self.remaining} remain.")
        m["complete"] = False
        m["planned"] = len(m["frames"]) + len(steps)
        m["rounds"].append(dict(name=name, start=len(m["frames"]), count=len(steps)))
        self.save()
        for group in _groups(steps):
            for step, f, scale, existing in self._take_group(group, name):
                self.last = f
                i = len(m["frames"]) + 1
                a = f.shot["image"]
                y, x = [np.flatnonzero(np.any(a, axis=j)) for j in (1, 0)]
                if y.size and x.size:
                    # A deliberately retained blank frame is useful to the
                    # reducer but is never a safe rollback destination.
                    self.previous = step.commands, step.branch
                    row, col = int(y[0]), int(x[0])
                    image = a[row : y[-1] + 1, col : x[-1] + 1]
                else:
                    row, col, image = 0, 0, a[:0, :0]
                path = self.path / f"{i:03}.npz"
                np.savez_compressed(path, image=image, origin=[row, col], shape=a.shape)
                record = dict(
                    asdict(step), normalisation=step.branch, drive_scale=scale,
                    file=path.name,
                    count=f.count + self.offset,
                    pixel_size_m=14e-6 * step.commands.binning,
                    sha256=sha256(path.read_bytes()).hexdigest(),
                )
                if not image.size:
                    record["blank"] = True
                m["frames"].append(record)
                m["acquisitions"] = f.count + self.offset
                self.save()
                if self.cleanup is not None:
                    if existing is not None:
                        self.s.existing = existing
                    self.cleanup(a)

    def _approach(self, commands, branch):
        # The steering polarity does not set the magnetic approach direction.
        # A zero branch can explicitly retain history in a separate study.
        if branch:
            for n, value in commands.lenses.items():
                if value:
                    self.s.move_lens(n, 0. if branch > 0 else 2.)

    def _take(self, step, before):
        self._approach(step.commands, step.branch)
        try:
            f = self.s.acquire(step.commands)
        except (ValueError, RuntimeError) as exc:
            # Ambiguous transport errors must never be retried.
            if str(exc) not in (EMPTY_MAP, "ValueError: " + EMPTY_MAP, "Camera returned no image."):
                raise
            return None, str(exc)
        if f is None:
            return None, "missing image"
        if f.commands != step.commands or f.count + self.offset != before + 1:
            raise RuntimeError("Unexpected camera setting or counter.")
        a = f.shot.get("image")
        if a is None or not isinstance(a, np.ndarray) or a.ndim != 2 or not a.size:
            return None, "missing image"
        if a.dtype.kind not in "uif" or (a.dtype.kind == "f" and not np.isfinite(a).all()):
            return None, "non-finite image"
        if a.dtype.kind != "u" and a.min() < 0:
            return None, "negative camera counts"
        if (step.mode in ("sample_out", "current") or any(any(xy) for xy in step.commands.deflectors.values())) and not a.any():
            # References cannot be fit without counts. They have no offset
            # to reduce, so retry the exact command once if budget permits.
            if step.mode in ("sample_out", "current"):
                return None, "empty reference"
            return f, "empty steering image"
        return f, None

    def _take_group(self, group, name):
        m, session = self.m, self.s
        first = group[0]
        cmd = first.commands
        key = (first.group, first.mode, tuple(sorted(cmd.lenses.items())), tuple(sorted(cmd.deflectors.items())))
        if first.branch >= 0:
            self.reduced.pop(key, None)
        start = self.reduced.get(key, 1.)
        steered = any(any(xy) for xy in cmd.deflectors.values())
        scales = SCALES[SCALES.index(start):] if steered else (1., 1.)
        for attempt, scale in enumerate(scales):
            pending = []
            before = m["acquisitions"]
            for j, original in enumerate(group):
                if self.stop is not None and self.stop.is_set():
                    raise InterruptedError("Acquisition stopped.")
                if self.remaining < 1:
                    raise LimitReached("Camera allowance exhausted.")
                step = scaled(original, scale)
                if self.progress:
                    note = f" / retry {attempt} at {scale:.0%}" if attempt else ""
                    self.progress(len(m["frames"]) + j, m["planned"],
                                  f"L3  /  {name}  /  {step.group}  /  {step.mode}{note}")
                f, reason = self._take(step, before + j)
                after = session.counter.used + self.offset
                if after - before not in ((j, j + 1) if reason else (j + 1,)):
                    raise RuntimeError("Unexpected camera counter after acquisition.")
                if reason:
                    paid = after - before
                    needed = m["planned"] - len(m["frames"])
                    # The standard Compact allowance reserves all planned shots.
                    # Never borrow from later blocks or exceed eight paid extras.
                    reserve = min(298, self.cap - m["start"]) if m.get("compact") else 0
                    if first.group == "open_pupil":
                        reserve = m["planned"] + 32
                    remaining = max(needed, reserve - len(m["frames"]))
                    retry = (attempt + 1 < len(scales) and self.remaining >= remaining
                             and self.extra + paid <= MAX_EXTRA)
                    if not retry and f is not None:
                        # Preserve actual blank frames. The reducer rejects the
                        # whole pair rather than inventing a nonzero signal.
                        pending.append((step, f, scale, getattr(session, "existing", None)))
                        continue
                    self.extra += paid
                    m.setdefault("retries", []).append(dict(
                        first=len(m["frames"])+1, failed=j, scale=scale, reason=reason,
                        before=before, after=after, commands=asdict(step.commands)))
                    m["acquisitions"] = after
                    self.save()
                    saved, branch = self.previous
                    self._approach(saved, branch)
                    session.apply_commands(saved)
                    if session.counter.used + self.offset != after:
                        raise RuntimeError("Rollback changed the acquisition count.")
                    if not retry:
                        raise LimitReached("No valid frame within the retry allowance.")
                    break
                pending.append((step, f, scale, getattr(session, "existing", None)))
            else:
                if first.branch > 0 and scale != 1.:
                    self.reduced[key] = scale
                return pending

    def finish(self):
        if len(self.m["frames"]) != self.m["planned"] or not self.m["frames"]:
            raise RuntimeError("Cannot finalize an incomplete experiment.")
        self.m["complete"] = True
        self.save()
