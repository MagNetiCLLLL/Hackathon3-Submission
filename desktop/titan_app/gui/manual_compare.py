"""Read-only comparison of recorded BM-Ceta frames and the inputs used for each."""

from math import isclose
from zipfile import BadZipFile

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
)

from titan_app.gui.camera import Viewer
from titan_app.gui.controls import Choice, PARAMETERS, Table
from titan_app.gui.ui_layout import fit_dialog


def _settings(frame, record):
    """Compare captured commands, never the live controls or practice truth."""
    c = frame.commands
    values = {("Specimen", "Position"): "In" if c.specimen else "Out",
              ("Source", "HT offset (V)"): c.ht_volts,
              ("Camera", "Exposure (ms)"): c.exposure_ms,
              ("Camera", "Binning"): c.binning}
    for name, value in c.lenses.items():
        values[name, "Excitation"] = value
    for name, (x, y) in c.deflectors.items():
        values[name, "X (units)"] = x
        values[name, "Y (units)"] = y
    context = record.get("context", {})
    if record.get("source") == "free":
        seed = context.get("noise_seed")
        values["Camera", "Noise seed"] = "Auto" if seed is None else str(seed)
    for key, value in (context.get("physical") or context.get("estimates") or {}).items():
        name, field = key.split(".") if isinstance(key, str) else key
        label, unit = PARAMETERS[field][:2]
        values[name, f"{label} ({unit})"] = value
    return values


def _raw_error(first, second):
    """Compare detector counts on the coarser physical grid without interpolation."""
    frames = (first, second)
    pitches = [f.shot.get("pixel_size_m") for f in frames]
    if not all(p and p > 0 and np.isfinite(p) for p in pitches):
        return "Pixel pitch unavailable"
    pitch = max(pitches)
    arrays = []
    for f in frames:
        image = f.shot["image"]
        ratio = pitch / f.shot["pixel_size_m"]
        k = round(ratio)
        h, w = image.shape
        if not isclose(ratio, k) or h % k or w % k:
            return "Pixel grids differ"
        if k > 1:
            image = image.reshape(h // k, k, w // k, k).sum(axis=(1, 3))
        arrays.append(image)
    a, b = arrays
    if a.shape != b.shape:
        return "Fields of view differ"
    absolute = squared = 0.
    for i in range(0, len(a), 128):
        delta = np.subtract(a[i:i+128], b[i:i+128], dtype=np.float64)
        absolute += np.abs(delta, out=delta).sum()
        squared += np.square(delta, out=delta).sum()
    return f"SSE {squared:.5g} counts²    /    L1 {absolute:,.0f} counts    /    {pitch * 1e6:g} µm grid"


def _display(value):
    if value is None:
        return "—"
    return value if isinstance(value, str) else f"{value:.11g}"


class CompareDialog(QDialog):
    """Select any two frames without loading commands into either column."""

    def __init__(self, store, current_frame, current_record, selected_id, parent=None, *, challenge=None):
        super().__init__(parent)
        self.store = store
        self.current = (current_frame, current_record or {})
        self.challenge = challenge
        self.setWindowTitle("Compare recorded images")
        layout = QVBoxLayout(self)
        images = QHBoxLayout()
        layout.addLayout(images, 2)
        self.selectors, self.viewers, self.details = [], [], []
        self.pairs = [None, None]
        slots = list(reversed(store.slots()))
        for i, side in enumerate(("A", "B")):
            panel = QVBoxLayout()
            images.addLayout(panel, 1)
            row = QHBoxLayout()
            panel.addLayout(row)
            tag = QLabel(side)
            tag.setObjectName("badge")
            row.addWidget(tag)
            selector = Choice()
            selector.setMinimumContentsLength(18)
            selector.setSizeAdjustPolicy(Choice.AdjustToMinimumContentsLengthWithIcon)
            if current_frame is not None:
                selector.addItem("Current Free Control" if challenge else "Current frame")
            if challenge:
                selector.addItem("Current challenge", "challenge")
            for j, (label, ident) in enumerate(slots):
                selector.addItem(f"{len(slots)-j}   /   {label}", ident)
            if not i and current_frame is None and selector.currentData() == selected_id and selector.count() > 1:
                selector.setCurrentIndex(1)
            if i:
                target = selector.findData(selected_id) if selected_id else -1
                if challenge and (target < 0 or selected_id == self.current[1].get("id")):
                    target = selector.findData("challenge")
                selector.setCurrentIndex(target if target >= 0 else min(1, selector.count() - 1))
            row.addWidget(selector, 1)
            self.selectors.append(selector)
            viewer = Viewer()
            self.viewers.append(viewer)
            detail, cursor = QLabel(), QLabel()
            detail.setWordWrap(True)
            detail.setTextFormat(Qt.PlainText)
            detail.setObjectName("status")
            self.details.append(detail)
            panel.addWidget(detail)
            panel.addWidget(viewer, 1)
            cursor.setObjectName("muted")
            viewer.readout.connect(cursor.setText)
            panel.addWidget(cursor)
            selector.currentIndexChanged.connect(lambda _, n=i: self._select(n))

        self.viewers[0].share_scale(self.viewers[1])
        tools = QHBoxLayout()
        layout.addLayout(tools)
        self.error_label = QLabel()
        self.error_label.setObjectName("heading")
        self.error_label.setWordWrap(True)
        self.error_label.setToolTip("SSE sums squared differences and L1 sums absolute differences in raw counts. "
                                    "If the camera binning differs, finer pixels are summed onto the coarser grid.")
        tools.addWidget(self.error_label, 1)
        self.filter = QCheckBox("Changes only")
        self.filter.setChecked(True)
        tools.addWidget(self.filter)
        fit = QPushButton("Fit both")
        fit.setAutoDefault(False)
        tools.addWidget(fit)
        for viewer in self.viewers:
            fit.clicked.connect(viewer.fit)
        self.table = Table(["Component", "Parameter", "A", "B", "B − A"], [165, 135, 135, 135])
        self.table.verticalHeader().setDefaultSectionSize(26)
        layout.addWidget(self.table, 1)
        bottom = QHBoxLayout()
        layout.addLayout(bottom)
        self.status = QLabel()
        self.status.setWordWrap(True)
        bottom.addWidget(self.status, 1)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        bottom.addWidget(close)
        self.filter.toggled.connect(self._populate)
        self._select(0)
        self._select(1)
        fit_dialog(self, 1040, 760)

    def _select(self, i):
        ident = self.selectors[i].currentData()
        viewer = self.viewers[i]
        try:
            if ident == "challenge":
                frame, record = self.challenge
            else:
                frame, record = self.store.read(ident) if ident else self.current
            raw = frame.shot["image"]
            source = "Free" if record.get("source") == "free" or frame.seed is None else "Challenge"
            seed = record.get("seed", frame.seed)
            label = f"Seed {seed}" if seed is not None else "Local model"
            detail = (f"{source}   /   {record.get('level', frame.level)}   /   "
                      f"{label}   /   {frame.commands.exposure_ms:g} ms   /   "
                      f"Bin {frame.commands.binning}   /   {raw.sum():,} counts")
            self.pairs[i] = (frame, _settings(frame, record))
            self.details[i].setText(detail)
            viewer.show()
            viewer.display(raw)
        except (OSError, BadZipFile, EOFError, ValueError, KeyError, TypeError) as exc:
            self.pairs[i] = None
            viewer.raw = None
            viewer.hide()
            viewer.readout.emit("")
            self.details[i].setText(f"Cannot read this frame. {exc}")
        self.error_label.setText(_raw_error(*(p[0] for p in self.pairs)) if all(self.pairs) else "")
        self._populate()

    def _populate(self):
        self.table.setRowCount(0)
        if not all(self.pairs):
            self.status.setText("Select two readable images.")
            return
        a, b = (pair[1] for pair in self.pairs)
        changed = shared = 0
        for key in a | b:
            x, y = a.get(key), b.get(key)
            numeric = isinstance(x, (float, int)) and isinstance(y, (float, int))
            different = not isclose(x, y, rel_tol=1e-13, abs_tol=1e-14) if numeric else x != y
            if None not in (x, y):
                shared += 1
            if different and None not in (x, y):
                changed += 1
            elif self.filter.isChecked():
                continue
            delta = (y - x if different else 0) if numeric else None
            self.table.row(*key, _display(x), _display(y), _display(delta))
        notes = [f"Differences in {changed} of {shared} shared inputs." if changed
                 else f"All {shared} shared inputs match."]
        if any(pair[0].seed is not None for pair in self.pairs):
            notes.append("Challenge physical values are estimates.")
        notes.append("Both images share a logarithmic count scale.")
        self.status.setText("  ".join(notes))
