"""Browse local paired training images and optionally stage one simulated column."""

import csv
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from PySide6.QtCore import QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from titan_app.gui.camera import Viewer
from titan_app.gui.controls import Choice, PARAMETERS, Table
from titan_app.titan import Commands, LEVEL_COUNTS
from titan_app.gui.ui_layout import fit_dialog


class TrainingReview(QDialog):
    def __init__(self, folder: Path, parent=None):
        super().__init__(parent)
        self.folder = Path(folder).resolve()
        meta = json.loads((self.folder / "manifest.json").read_text("utf8"))
        self.level = meta["level"]
        cmd = meta["commands"]
        self.commands = Commands(**(cmd | {"deflectors": {k: tuple(v) for k, v in cmd["deflectors"].items()}}))
        self.selected = None
        names = meta["parameter_names"]
        self.axes = [tuple(name.split(".")) for name in names]
        active, fixed = set(meta["active"]), set(meta["fixed"])
        if (LEVEL_COUNTS.get(self.level) != len(names) or len(set(names)) != len(names)
                or active | fixed != set(names) or active & fixed):
            raise ValueError("Invalid parameter list for this training level.")
        with (self.folder / "index.csv").open(encoding="utf8", newline="") as f:
            self.rows = {r["id"]: (r["file"], r["split"]) for r in csv.DictReader(f)}

        self.setWindowTitle(f"{self.level} training pairs  /  {self.folder.name}")
        layout = QVBoxLayout(self)
        nav = QHBoxLayout()
        layout.addLayout(nav)
        badge = QLabel(self.level)
        badge.setObjectName("badge")
        nav.addWidget(badge)
        self.source = Choice()
        self.source.addItem(f"All pairs ({len(self.rows)})")
        self._add_matches()
        self.source.setToolTip("Nearest candidates are training examples. Lower scores indicate closer images.")
        nav.addWidget(self.source)
        self.previous, self.next = QPushButton("Previous"), QPushButton("Next")
        self.selector = Choice()
        self.selector.setMinimumContentsLength(14)
        self.selector.setSizeAdjustPolicy(Choice.AdjustToMinimumContentsLengthWithIcon)
        nav.addWidget(self.previous)
        nav.addWidget(self.selector, 1)
        nav.addWidget(self.next)
        self.previous.clicked.connect(lambda: self.selector.setCurrentIndex(self.selector.currentIndex() - 1))
        self.next.clicked.connect(lambda: self.selector.setCurrentIndex(self.selector.currentIndex() + 1))

        images = QHBoxLayout()
        layout.addLayout(images, 2)
        self.fit = QPushButton("Fit both")
        nav.addWidget(self.fit)
        self.viewers = []
        for title in ("Specimen in", "Specimen out"):
            column = QVBoxLayout()
            images.addLayout(column, 1)
            label, viewer, cursor = QLabel(title), Viewer(), QLabel()
            self.viewers.append((title, label, viewer))
            label.setObjectName("status")
            cursor.setObjectName("muted")
            viewer.readout.connect(cursor.setText)
            self.fit.clicked.connect(viewer.fit)
            column.addWidget(label)
            column.addWidget(viewer, 1)
            column.addWidget(cursor)

        self.table = Table(["Component", "Parameter", "Unit", "Center", "Sample value", "Sampling"],
                           [124, 80, 164, 180, 94])
        self.table.verticalHeader().setDefaultSectionSize(26)
        for name, (component, key), center in zip(names, self.axes, meta["center"], strict=True):
            field, unit = PARAMETERS[key][:2]
            varied = name in active
            i = self.table.row(component, field, unit, center, "", "Active" if varied else "Fixed")
            self.table.item(i, 5).setForeground(QColor("#08615c" if varied else "#52687c"))
        layout.addWidget(self.table, 1)
        footer = QHBoxLayout()
        layout.addLayout(footer)
        self.status = QLabel()
        self.status.setWordWrap(True)
        footer.addWidget(self.status, 1)
        browse = QPushButton("Open folder")
        browse.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.folder))))
        self.stage = QPushButton("Stage in Free Control")
        self.stage.setToolTip("Stage physical parameters and independent controls. Keep the linked lens excitations.")
        self.stage.setObjectName("primary")
        self.stage.clicked.connect(self._stage)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        for button in (browse, self.stage, close):
            button.setAutoDefault(False)
            footer.addWidget(button)
        self.summary = (f"{len(active)} active   /   {len(fixed)} fixed     ·     "
                        f"{self.commands.exposure_ms:g} ms     ·     Binning {self.commands.binning}")
        self.source.currentIndexChanged.connect(self._populate)
        self.selector.currentIndexChanged.connect(self._display)
        self._populate()
        fit_dialog(self, 980, 760)

    def _add_matches(self):
        for path in sorted(self.folder.glob("match_*.json")):
            try:
                match = json.loads(path.read_text("utf8"))
                if match["level"] != self.level:
                    continue
                ranked = sorted((int(c["rank"]), c["id"], float(c["score"])) for c in match["candidates"])
                if ranked and all(self.rows[ident][1] == "train" for _, ident, _ in ranked):
                    self.source.addItem(f'Nearest to seed {match["seed"]} ({len(ranked)})', ranked)
            except (OSError, ValueError, KeyError, TypeError):
                continue  # A stale or incomplete report must not block the full index.

    def _populate(self):
        self.selector.blockSignals(True)
        self.selector.clear()
        ranked = self.source.currentData()
        if ranked:
            for rank, ident, score in ranked:
                self.selector.addItem(f"Rank {rank}    {ident}    train    score {score:.6f}", ident)
        else:
            for ident, (_, split) in self.rows.items():
                self.selector.addItem(f"{ident}    {split}", ident)
        self.selector.blockSignals(False)
        self._display(self.selector.currentIndex())

    def _display(self, index):
        self.selector.setToolTip(self.selector.currentText())
        self.previous.setEnabled(index > 0)
        self.next.setEnabled(0 <= index < self.selector.count() - 1)
        self.stage.setEnabled(False)
        self.fit.setEnabled(False)
        self.table.hide()
        self.values = None
        for title, label, viewer in self.viewers:
            label.setText(title)
            viewer.raw = None
            viewer.readout.emit("")
            viewer.hide()
        if index < 0:
            self.status.setText("No pairs saved yet.")
            return
        ident = self.selector.currentData()
        try:
            path = (self.folder / self.rows[ident][0]).resolve()
            if not path.is_relative_to(self.folder):
                raise ValueError("Image path outside this dataset.")
            with np.load(path, allow_pickle=False) as data:
                values = data["parameters"]
                if values.shape != (len(self.axes),) or not np.isfinite(values).all():
                    raise ValueError("Invalid sample parameters.")
                for (title, label, viewer), key in zip(self.viewers, ("image_in", "image_out")):
                    raw = data[key]
                    if raw.dtype != np.uint32 or raw.ndim != 2:
                        raise ValueError("Expected a 2D uint32 image.")
                    viewer.display(raw)
                self.values = dict(zip(self.axes, values.astype(float).tolist()))
        except (OSError, ValueError, TypeError, KeyError, BadZipFile, EOFError) as error:
            self.status.setText(f"Cannot display pair {ident}. {error}")
            return
        for i, value in enumerate(self.values.values()):
            self.table.item(i, 4).setText(str(value))
        for title, label, viewer in self.viewers:
            label.setText(f"{title}    ·    {int(viewer.raw.sum()):,} counts")
            viewer.show()
        self.table.show()
        self.status.setText(self.summary)
        self.fit.setEnabled(True)
        self.stage.setEnabled(True)

    def _stage(self):
        self.selected = self.values.copy()
        self.accept()
