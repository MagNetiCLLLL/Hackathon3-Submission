"""Acquire and replay counted L3 images with only commanded settings and image pixels."""

from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
import tempfile
from io import BytesIO
from zipfile import BadZipFile

import numpy as np

from titan_app.free_preview import publish_frame
from titan_app.imaging.l3_recovery import capture_block
from titan_app.solvers.l1_protocol import write_json
from titan_app.solvers.l3_compact import SELECTIVE, acquisition_step
from titan_app.solvers.exposure_policy import adapt_steps, reference_rate
from titan_app.solvers.l3_solver import l3_plan
from titan_app.titan import Commands


def remove_duplicate(directory, camera, image, exclude=()):
    """Remove only an exact redundant harness copy after the NPZ is durable."""
    if not directory.is_dir() or directory.is_symlink():
        return
    shot = camera.m["frames"][-1]
    raw = (camera.path / shot["file"]).read_bytes()
    if sha256(raw).hexdigest() != shot["sha256"]:
        raise ValueError("Archived image checksum failed. Retaining the harness copy.")
    with np.load(BytesIO(raw), allow_pickle=False) as npz:
        a, (y, x), shape = npz["image"], npz["origin"], npz["shape"]
    if (
        a.dtype != image.dtype
        or tuple(shape) != image.shape
        or image.dtype != np.uint32
        or not np.array_equal(a, image[y : y + a.shape[0], x : x + a.shape[1]])
        or a.sum() != image.sum()
    ):
        raise ValueError("Image crop is not lossless. Retaining the harness copy.")
    for path in directory.glob("column_*.npy"):
        if path in exclude or path.is_symlink() or not path.is_file():
            continue
        try:
            copy = np.load(path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError, EOFError, BadZipFile):
            continue
        if isinstance(copy, np.lib.npyio.NpzFile):
            copy.close()
            continue
        matched = copy.dtype == image.dtype and np.array_equal(copy, image)
        del copy
        if matched:
            path.unlink()
            break


MAX_BUILD = 100_000
DEFAULT_LIMIT = 3000


def first_steps(defaults, *, reduced_drive=False):
    """Use a longer, fixed exposure for on-axis illumination calibration."""
    from titan_app.calibration.calibration_plan import DL, COILS

    for s in l3_plan(defaults):
        if reduced_drive and s.group == DL and s.commands.lenses[DL] == 0.75 and s.mode == COILS[1]:
            # Keep both branches matched when retaking a slow high-drive pair.
            coils = s.commands.deflectors | {COILS[1]: (3.5 * s.sign, 0.0)}
            s = replace(s, commands=replace(s.commands, deflectors=coils))
        yield replace(s, commands=replace(s.commands, exposure_ms=20.0)) if s.mode == "current" else s


class Camera:
    def __init__(self, session, folder, cap=DEFAULT_LIMIT, progress=None, stop=None, on_preview=None,
                 *, sampling="native", checkpoint=None):
        if sampling not in ("selective", "native"):
            raise ValueError("Expected selective or native detector sampling.")
        self.checkpoint = checkpoint
        self.s, self.path = session, Path(folder)
        self.offset = 0
        self.reserve = 0
        self.reduced = {}
        self.stop, self.progress = stop, progress
        self.on_preview = on_preview
        info, c = session.info(), session.counter
        if info["level"] != "L3" or not 1 <= cap <= MAX_BUILD:
            raise ValueError("Expected L3 with a positive limit up to 100,000.")
        self.cap = min(cap, c.limit) if c.limit is not None else cap
        self.defaults = Commands.from_state(session.column.state())
        self.path.mkdir(exist_ok=True, parents=True)
        self.manifest = self.path / "experiment.json"
        if self.manifest.exists() or any(self.path.glob("*.npz")):
            raise FileExistsError("Choose a fresh experiment directory.")
        self.m = dict(
            version=4,
            native_4k=sampling == "native",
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
        if sampling == "selective":
            self.m["sampling_policy"] = SELECTIVE
        self.save()

    def save(self):
        used = getattr(self.s, "budget_used", None)
        if not self.offset and type(used) in (int, float) and self.s.counter.used == self.m["acquisitions"]:
            self.m["budget_used"] = used
        else:
            self.m.pop("budget_used", None)
        write_json(self.manifest, self.m)

    @property
    def remaining(self):
        return max(0, self.cap - self.offset - self.s.counter.used)

    def capture(self, steps, name):
        m = self.m
        steps = [acquisition_step(s, m) for s in steps]
        if m.get("auto_exposure"):
            steps = adapt_steps(steps, m.get("reference_rate"), mixed=m.get("sampling_policy") == SELECTIVE)
        if self.remaining < len(steps):
            raise ValueError(f"{name} needs {len(steps)} frames, only {self.remaining} remain.")
        m["complete"] = False
        m["planned"] = len(m["frames"]) + len(steps)
        first = m.get("requested", len(m["frames"])) + 1
        m["requested"] = first - 1 + len(steps)
        block = dict(name=name, start=len(m["frames"]), count=len(steps),
                     first=first, requested=len(steps), before=m["acquisitions"])
        m["rounds"].append(block)
        self.save()
        temp = Path(tempfile.gettempdir()) / "tem_twin_column"
        for step, f, fields, existing in capture_block(self, steps, block):
            i = len(m["frames"]) + 1
            cleanup = getattr(self, "cleanup", None)
            self.last = f
            a = f.shot["image"]
            side = 4096 // step.commands.binning
            if a.dtype != np.uint32 or a.shape != (side, side):
                raise ValueError(f"Unexpected camera geometry or dtype for frame {i}.")
            if self.on_preview is not None:
                publish_frame(self.on_preview, f, count=f.count + self.offset)
            y, x = [np.flatnonzero(np.any(a, axis=j)) for j in (1, 0)]
            if y.size and x.size:
                row, col = int(y[0]), int(x[0])
                image = a[row : y[-1] + 1, col : x[-1] + 1]
            else:
                row, col, image = 0, 0, a[:0, :0]
            if step.mode == "sample_out" and m.get("auto_exposure"):
                m["reference_rate"] = reference_rate(image, (row, col), a.shape, step.commands.exposure_ms)
            path = self.path / f"{i:03}.npz"
            np.savez_compressed(path, image=image, origin=[row, col], shape=a.shape)
            record = dict(
                asdict(step),
                **fields,
                file=path.name,
                count=f.count + self.offset,
                pixel_size_m=14e-6 * step.commands.binning,
                sha256=sha256(path.read_bytes()).hexdigest(),
            )
            m["frames"].append(record)
            m["acquisitions"] = f.count + self.offset
            self.save()
            if cleanup is not None:
                cleanup(a)
            else:
                remove_duplicate(temp, self, a, existing)

    def finish(self):
        if (len(self.m["frames"]) != self.m["planned"]
                or not (self.m["frames"] or self.m.get("steering_retries"))):
            raise RuntimeError("Cannot finalize an incomplete experiment.")
        self.m["complete"] = True
        self.save()
