"""Review the saved frames of one scan without opening a simulator."""

import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from titan_app.gui.camera import Viewer
from titan_app.gui.controls import Choice, NAMES, PARAMETERS
from titan_app.gui.ui_layout import fit_dialog


def _point_label(point):
    name, key = point["name"], point["key"]
    if point["value"] is None or not key:
        return "Scan center"
    field, unit = PARAMETERS[key][:2] if key in PARAMETERS else (key.replace("_", " "), "")
    offset = point["offset"]
    step = f"{offset:+d}" if offset else "center"
    value = f'{point["value"]:.12g} {unit}'.strip()
    return f"{NAMES.get(name, name)} / {field} = {value}  ({step})"


class ScanReview(QDialog):
    def __init__(self, folder: Path, parent=None):
        super().__init__(parent)
        self.folder = folder.resolve()
        data = json.loads((self.folder / "manifest.json").read_text(encoding="utf-8"))
        self.points = data["points"]
        self.setWindowTitle(f'{data["level"]} / Seed {data["seed"]} / {data["kind"].title()} scan')
        layout = QVBoxLayout(self)
        nav = QHBoxLayout()
        self.previous = QPushButton("Previous")
        self.next = QPushButton("Next")
        self.selector = Choice()
        self.selector.setMinimumContentsLength(18)
        self.selector.setSizeAdjustPolicy(Choice.AdjustToMinimumContentsLengthWithIcon)
        self.selector.currentTextChanged.connect(self.selector.setToolTip)
        for i, point in enumerate(self.points, 1):
            self.selector.addItem(f"{i} / {len(self.points)}    {_point_label(point)}")
        self.previous.clicked.connect(lambda: self.selector.setCurrentIndex(self.selector.currentIndex() - 1))
        self.next.clicked.connect(lambda: self.selector.setCurrentIndex(self.selector.currentIndex() + 1))
        nav.addWidget(self.previous)
        nav.addWidget(self.selector, 1)
        nav.addWidget(self.next)
        layout.addLayout(nav)

        self.viewer = Viewer()
        layout.addWidget(self.viewer, 1)
        footer = QHBoxLayout()
        status = QLabel(data["status"].capitalize())
        status.setObjectName("badge")
        footer.addWidget(status)
        self.readout = QLabel()
        self.readout.setWordWrap(True)
        self.viewer.readout.connect(self.readout.setText)
        footer.addWidget(self.readout, 1)
        self.fit = QPushButton("Fit")
        self.fit.clicked.connect(self.viewer.fit)
        footer.addWidget(self.fit)
        browse = QPushButton("Open folder")
        browse.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.folder))))
        footer.addWidget(browse)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        footer.addWidget(close)
        layout.addLayout(footer)
        self.selector.currentIndexChanged.connect(self._show_point)
        self._show_point(self.selector.currentIndex())
        fit_dialog(self, 800, 680)

    def _show_point(self, index):
        self.previous.setEnabled(index > 0)
        self.next.setEnabled(0 <= index < len(self.points) - 1)
        self.viewer.hide()
        self.fit.setEnabled(False)
        if index < 0:
            self.readout.setText("No saved frames.")
            return
        item = self.points[index]
        try:
            with np.load(self.folder / item["file"], allow_pickle=False) as frame:
                self.viewer.display(frame["image"])  # Viewer.raw owns the array after the archive closes.
        except (OSError, ValueError, KeyError, BadZipFile, EOFError) as error:
            self.readout.setText(f'Cannot display {item["file"]}. {error}')
            return
        self.viewer.show()
        self.fit.setEnabled(True)
