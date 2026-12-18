"""Persist individual Titan frames and named Free Control comparisons.

The lossless NPZ contains 'image' and a JSON 'record'. The same record is one
line of frames.jsonl, with paths relative to the selected folder. PNGs are
display previews only. Reading a comparison never contacts either simulator.
"""

from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from PySide6.QtCore import QLockFile
from PySide6.QtGui import QImage

from titan_app.gui.camera import preview
from titan_app.titan import Commands, Frame, is_practice


def _plain(value):
    """Retain SI values and turn (component, parameter) keys into dotted names."""
    if isinstance(value, dict):
        return {".".join(k) if isinstance(k, tuple) else k: _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _append(path, line):
    """Publish a complete UTF-8 record under the folder lock, or undo a failed write."""
    data = (line + "\n").encode("utf-8")
    with path.open("a+b", buffering=0) as f:
        start = f.seek(0, os.SEEK_END)
        if start:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                raise OSError(f"An incomplete record needs recovery in {path}.")
        try:
            if f.write(data) != len(data):
                raise OSError(f"Short write to {path}.")
            os.fsync(f.fileno())
        except OSError:
            f.truncate(start)
            raise


class ManualStore:
    def __init__(self, root):
        self.root = Path(root)
        self.log = self.root / "frames.jsonl"
        self._pins = self.root / "slots.jsonl"

    @contextmanager
    def _locked(self):
        # The GUI and a second session can share the same chosen directory.
        lock = QLockFile(str(self.root / ".titan-manual.lock"))
        if not lock.tryLock(5000):
            raise OSError(f"Cannot lock the output folder {self.root} ({lock.error().name}).")
        try:
            yield
        finally:
            lock.unlock()

    def _raw_path(self, record_id):
        if not re.fullmatch(r"[0-9]{8}_[0-9]{6}_[0-9]{6}Z_(challenge|free)_[a-f0-9]{12}", record_id):
            raise ValueError("Invalid image ID.")
        return self.root / "frames" / f"{record_id}.npz"

    def save(self, frame, context):
        """Save the acquired frame together with a snapshot of the inputs that produced it."""
        context = _plain(context)
        source = context["source"]
        if source not in ("challenge", "free"):
            raise ValueError(f"Unknown frame source {source!r}.")
        if source == "challenge":
            context.update(level=frame.level, seed=frame.seed)
        if source != "challenge" or frame.seed is None or not is_practice(frame.seed):
            context.pop("truth", None)

        now = datetime.now(timezone.utc)
        uid = f"{now:%Y%m%d_%H%M%S_%f}Z_{source}_{uuid4().hex[:12]}"
        raw = self._raw_path(uid)
        png = self.root / "previews" / f"{uid}.png"
        image = frame.shot["image"]
        # A Free Control frame may use the complete physical model (L3) for an
        # L1 or L2 experiment. Keep the two identities unambiguous.
        record = _plain(dict(
            version=1, id=uid, timestamp_utc=now.isoformat(), source=source,
            level=context.get("level", frame.level), seed=context.get("seed", frame.seed),
            frame_level=frame.level, frame_seed=frame.seed, count=frame.count, budget=frame.budget,
            commands=asdict(frame.commands), context=context,
            shot={k: v for k, v in frame.shot.items() if k != "image"},
            shape=list(image.shape), dtype=str(image.dtype),
            raw=raw.relative_to(self.root).as_posix(), preview=png.relative_to(self.root).as_posix(),
        ))
        encoded = json.dumps(record, ensure_ascii=False, allow_nan=False)
        raw.parent.mkdir(parents=True, exist_ok=True)
        png.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.root, prefix=".frame-") as staging:
            tmp_raw = Path(staging) / "image.npz"
            tmp_png = Path(staging) / "preview.png"
            np.savez_compressed(tmp_raw, image=image, record=encoded)
            pixels = np.ascontiguousarray(preview(image))
            height, width = pixels.shape
            display = QImage(pixels.data, width, height, pixels.strides[0], QImage.Format_Grayscale8)
            if not display.save(str(tmp_png), "PNG"):
                raise OSError(f"Could not save the preview to {png}.")
            with self._locked():
                if raw.exists() or png.exists():
                    raise FileExistsError(uid)
                tmp_raw.replace(raw)
                try:
                    tmp_png.replace(png)
                    _append(self.log, encoded)
                except OSError:
                    raw.unlink(missing_ok=True)
                    png.unlink(missing_ok=True)
                    raise
        return record

    def pin(self, record, label, *, step_sizes=None):
        """Add a name for an existing local frame without copying its detector data."""
        uid = record["id"]
        if record["source"] != "free" or "_free_" not in uid:
            raise ValueError("Only Free Control frames can be pinned.")
        raw = self._raw_path(uid)
        if not raw.is_file():
            raise FileNotFoundError(raw)
        item = dict(label=label.strip() or uid, id=uid, pinned_utc=datetime.now(timezone.utc).isoformat())
        if step_sizes is not None:
            # A step can be changed after the image was captured, without another exposure.
            item["step_sizes"] = _plain(step_sizes)
        with self._locked():
            _append(self._pins, json.dumps(item, ensure_ascii=False))

    def slots(self):
        """List comparisons in pin order without loading any images."""
        return [(row["label"], row["id"]) for row in self.slot_entries()]

    def slot_entries(self):
        if not self._pins.exists():
            return []
        with self._locked(), self._pins.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    def read(self, record_id):
        """Reconstruct the original counts and command types, regardless of current GUI state."""
        with np.load(self._raw_path(record_id), allow_pickle=False) as archive:
            record = json.loads(archive["record"].item())
            image = archive["image"]
        if (record["id"] != record_id or list(image.shape) != record["shape"]
                or str(image.dtype) != record["dtype"]):
            raise ValueError("The saved frame does not match its metadata.")
        args = dict(record["commands"])
        args["deflectors"] = {name: tuple(xy) for name, xy in args["deflectors"].items()}
        frame = Frame(record["frame_level"], record["frame_seed"], record["count"], record["budget"],
                      Commands(**args), dict(record["shot"], image=image))
        return frame, record
