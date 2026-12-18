"""Read-only live and archived L3 policy decisions. No column or image data are opened."""

import json
from math import isfinite
from pathlib import Path
from statistics import fmean

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDialog, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
    QHeaderView, QLabel, QPushButton, QSizePolicy, QStyledItemDelegate, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from titan_app.environment import HERE
from titan_app.gui.controls import Choice, NAMES, PARAMETERS
from titan_app.gui.ui_layout import fit_dialog
from titan_app.gui.uncertainty_view import sigma_color, sigma_text

EXAMPLE = HERE / "examples" / "l3_anchors"


def _records(items):
    return [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []


def _number(x):
    return type(x) in (int, float) and abs(x) < 1e100 and isfinite(x)


def _sigmas(values):
    if not isinstance(values, dict):
        return {}
    return {axis: v for axis, v in values.items() if "." in axis and _number(v) and v >= 0}


def _fits(report):
    """Read the unrescaled widths, before the separate final calibration pass."""
    fits = {}
    for checkpoint in _records(report.get("checkpoints")):
        x, estimates = checkpoint.get("acquisitions"), checkpoint.get("unscaled_estimates")
        if not _number(x) or not isinstance(estimates, dict):
            continue
        widths = _sigmas({f"{name}.{field}": pair[1] for name, fields in estimates.items()
                          if isinstance(fields, dict) for field, pair in fields.items()
                          if isinstance(pair, list) and len(pair) == 2})
        if widths:
            fits[x] = widths
    return fits


def _projections(early):
    """Projected uncertainty against planned pair cost, before any actual fit."""
    points, count = {}, 0
    if not isinstance(early, dict):
        return points
    for step, choice in zip(_records(early.get("decisions")), _records(early.get("selected"))):
        frames = choice.get("frames")
        if type(frames) is not int or frames <= 0:
            return {}
        if not count:
            points[0] = _sigmas(step.get("sigma_before"))
        count += frames
        points[count] = _sigmas(step.get("sigma_after"))
    return points


def _timeline(report, fits):
    """Stable keys keep historical selections pinned when another live round arrives."""
    steps = {}
    early = report.get("early")
    rounds = _records(report.get("rounds"))
    entries = [(0, early)] if isinstance(early, dict) else []
    for index, entry in entries + list(enumerate(rounds, 1)):
        decisions = _records(entry.get("decisions"))
        chosen = _records(entry.get("selected"))
        if not decisions and not chosen:
            continue
        title = f"Round {index}" if index else "C2 anchors"
        start = entry.get("start")
        end = entry.get("end") if index else min(fits, default=None)
        if not decisions:  # Pre-trace archives contain only the packets that were selected.
            decisions = [dict(candidates=[
                dict(label=c.get("mode"), component=c.get("component"), frames=c.get("frames"),
                     score=c.get("expected_gain_per_image"), reason="Selected") for c in chosen],
                sigma_before=fits.get(start, {}) if _number(start) else {})]
        for j, step in enumerate(decisions, 1):
            caption = f"{title}   ·   Packet {j} / {len(decisions)}" if entry.get("decisions") else title
            if _number(start):
                caption += f"   ·   Planned at {start} images"
            steps[index, j] = caption, step, end if _number(end) else None
    if not steps and fits:
        for j, count in enumerate(sorted(fits)):
            steps[-1, j] = f"Fit   ·   {count} images", {}, count
    return steps


def _label(text="", style="muted"):
    label = QLabel(text)
    label.setTextFormat(Qt.PlainText)
    label.setObjectName(style)
    return label


class _Table(QTableWidget):
    def __init__(self, labels):
        super().__init__(0, len(labels))
        self.setHorizontalHeaderLabels(labels)
        self.setWordWrap(False)
        self.setShowGrid(False)
        self.verticalHeader().hide()
        self.verticalHeader().setMinimumSectionSize(17)
        self.verticalHeader().setDefaultSectionSize(23)
        self.horizontalHeader().setMinimumSectionSize(30)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.NoSelection)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)


class _Tint(QStyledItemDelegate):
    """Paint under the text even with the application's item-border stylesheet."""

    def paint(self, painter, option, index):
        brush = index.data(Qt.BackgroundRole)
        if brush:
            painter.fillRect(option.rect.adjusted(1, 1, -1, -1), brush)
        super().paint(painter, option, index)


class _Heatmap(_Table):
    """One row per component. Lens and deflector gains share a single column."""

    def __init__(self):
        super().__init__(["Component", "z", "Width", "Gain", "Hyst.", "Rot."])
        self.setItemDelegate(_Tint(self))
        header = self.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Fixed)
        self.setColumnWidth(0, 104)
        self.setMouseTracking(True)
        self.setAccessibleName("Parameter uncertainty by component")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_rows()

    def _fit_rows(self):
        height = self.viewport().height() // max(1, self.rowCount())
        self.verticalHeader().setDefaultSectionSize(max(self.fontMetrics().height() + 1, height))

    def populate(self, values, prior, stages):
        columns = {"z_mm": 1, "half_width_mm": 2, "gain": 3, "gain_mT_per_unit": 3,
                   "hysteresis": 4, "rotation_deg": 5}
        axes = prior.keys() | values.keys()
        names = {a.split(".")[0] for a in axes}
        order = [n for n in NAMES if n in names] + sorted(names - NAMES.keys())
        rows = {n: i for i, n in enumerate(order)}
        self.clearContents()
        self.setRowCount(len(rows))
        for name, row in rows.items():
            label = QTableWidgetItem(NAMES.get(name, name))
            label.setToolTip(name)
            self.setItem(row, 0, label)
        for axis in axes:
            name, key = axis.split(".", 1)
            if key not in columns:
                continue
            value, scale = values.get(axis), prior.get(axis)
            text = "—"
            if value is not None:
                text = f"{value:.3g}"
                if scale:
                    text = sigma_text(value / scale)
            item = QTableWidgetItem(text)
            item.setTextAlignment(Qt.AlignCenter)
            if value is not None and scale:
                item.setBackground(QColor(sigma_color(value / scale)))
            field, unit = PARAMETERS[key][:2]
            info = [f"{NAMES.get(name, name)}   ·   {field}"]
            for stage, widths in stages:
                if axis in widths:
                    info.append(f"{stage}   {widths[axis]:.6g} {unit}")
            if scale:
                info.append(f"Prior σ   {scale:.6g} {unit}")
            item.setToolTip("\n".join(info))
            self.setItem(rows[name], columns[key], item)
        self._fit_rows()


class _Convergence(QWidget):
    """Only compare common parameters. Missing widths cannot reduce the mean."""

    def __init__(self):
        super().__init__()
        self.points = []
        self.planned = False
        self.highlight = None
        self.setMinimumHeight(54)

    def plot(self, fits, prior, *, planned=False):
        self.planned = planned
        self.highlight = None
        self.setAccessibleName("Projected uncertainty by planned anchor images" if planned else
                               "Mean fitted uncertainty relative to prior by official image count")
        axes = set(prior)
        for widths in fits.values():
            axes.intersection_update(widths)
        self.points = [(x, fmean(widths[a] / prior[a] for a in axes))
                       for x, widths in sorted(fits.items())] if axes else []
        self.setToolTip(f"{'Forecast' if planned else 'Refit'} · mean σ / prior σ across {len(axes)} parameters.\n"
                        + "\n".join(f"{x} images    {y:.3%}" for x, y in self.points))
        self.update()

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.setPen(QColor("#52687c"))
            if not self.points:
                p.drawText(self.rect(), Qt.AlignCenter, "Requires a completed fit and prior scales")
                return
            p.setRenderHint(QPainter.Antialiasing)
            left, right = 51, self.width() - 23
            top, bottom = 10, self.height() - 23
            first, last = self.points[0][0], self.points[-1][0]
            values = [y for x, y in self.points]
            margin = max(.0001, .01 * max(values), (max(values) - min(values)) * .12)
            low, high = max(0., min(values) - margin), max(values) + margin
            for y, value in ((top, high), (bottom, low)):
                p.setPen(QColor("#dbe3ea"))
                p.drawLine(left, y, right, y)
                p.setPen(QColor("#52687c"))
                p.drawText(QRectF(0, y - 10, left - 5, 20), Qt.AlignRight | Qt.AlignVCenter, f"{value:.2%}")
            previous = None
            for x, y in self.points:
                px = left + (right - left) * (x - first) / max(1, last - first)
                point = QPointF(px, bottom - (bottom - top) * (y - low) / (high - low))
                p.setPen(QPen(QColor("#0b716a"), 2))
                if previous is not None:
                    p.drawLine(previous, point)
                radius = 4.0 if x == self.highlight else 2.8
                p.setBrush(QColor("#f8be62" if x == self.highlight else "#0b716a"))
                p.drawEllipse(point, radius, radius)
                if x in (first, last):
                    p.setPen(QColor("#52687c"))
                    p.drawText(QRectF(px - 25, bottom + 1, 50, 20), Qt.AlignCenter, str(x))
                previous = point
            label = "Planned anchor images" if self.planned else "Official images"
            p.drawText(QRectF(left, bottom + 1, right - left, 20), Qt.AlignCenter, label)


class DecisionDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.folder = self._stamp = None
        self.steps, self.fits, self.prior = {}, {}, {}
        self.stages, self.candidates = [], []
        self.setWindowTitle("L3 decisions")
        self.setStyleSheet("""
            QTableWidget::item { padding: 0 2px; border: 1px solid white; }
            QTableWidget::item:selected { background: #e3f3f1; color: #075f59; }
            QHeaderView::section { padding: 2px; }
            QHeaderView::section:first { padding-left: 3px; }
            QLabel#metric { color: #0b716a; font-weight: 600; }
            QLabel#section { font-weight: 600; font-size: 14px; }
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 9)
        layout.setSpacing(6)
        top = QHBoxLayout()
        layout.addLayout(top)
        top.addWidget(_label("L3 decisions", "heading"))
        self.status = _label()
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        top.addWidget(self.status, 1)
        self.summary = _label("", "metric")
        top.addWidget(self.summary)
        self.example = QPushButton("Offline example")
        self.example.setToolTip("Replay a local forecast with hypothetical illumination uncertainty. No camera calls.")
        self.example.clicked.connect(self._example)
        top.addWidget(self.example)
        browse = QPushButton("Open run…")
        browse.clicked.connect(self._browse)
        top.addWidget(browse)
        self.empty = _label("Start an L3 solve or open a run folder containing policy.json.")
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setWordWrap(True)
        layout.addWidget(self.empty, 1)
        self.body = QWidget()
        self.body.hide()
        layout.addWidget(self.body, 1)
        grid = QGridLayout(self.body)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(7)
        grid.setColumnStretch(0, 44)
        grid.setColumnStretch(1, 56)
        grid.setRowStretch(1, 3)
        grid.setRowStretch(3, 1)
        nav = QHBoxLayout()
        self.previous = QPushButton("Previous")
        self.next = QPushButton("Next")
        self.selector = Choice()
        self.selector.setAccessibleName("Decision history")
        self.selector.setSizeAdjustPolicy(Choice.AdjustToMinimumContentsLengthWithIcon)
        self.follow = QCheckBox("Follow latest")
        self.follow.setChecked(True)
        nav.addWidget(self.previous)
        nav.addWidget(self.selector, 1)
        nav.addWidget(self.next)
        nav.addWidget(self.follow)
        grid.addLayout(nav, 0, 0, 1, 2)

        def card(row, column, span=1):
            frame = QFrame()
            frame.setObjectName("card")
            box = QVBoxLayout(frame)
            box.setContentsMargins(9, 6, 9, 7)
            box.setSpacing(4)
            grid.addWidget(frame, row, column, span, 1)
            return box

        left = card(1, 0, 3)
        title = QHBoxLayout()
        title.addWidget(_label("Uncertainty", "section"))
        self.stage = Choice()
        self.stage.setAccessibleName("Uncertainty snapshot")
        self.stage.setSizeAdjustPolicy(Choice.AdjustToMinimumContentsLengthWithIcon)
        title.addWidget(self.stage, 1)
        left.addLayout(title)
        self.heat = _Heatmap()
        left.addWidget(self.heat, 1)
        self.legend = _label()
        left.addWidget(self.legend)
        self.context = _label()
        self.context.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        left.addWidget(self.context)

        ranking = card(1, 1)
        line = QHBoxLayout()
        line.addWidget(_label("Probe ranking", "section"))
        self.rank_note = _label()
        line.addWidget(self.rank_note, 1, Qt.AlignRight)
        ranking.addLayout(line)
        self.ranking = _Table(["Probe settings", "Shots", "Gain / shot", "Decision"])
        self.ranking.setAccessibleName("Ranked candidates and selection reasons")
        self.ranking.setSelectionMode(QAbstractItemView.SingleSelection)
        self.ranking.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.ranking.horizontalHeaderItem(2).setToolTip(
            "Predicted drop in weighted σ / prior σ divided by the number of official images.\n"
            "Z has four times the weight of other fields. Later rounds also apply component weights.")
        header = self.ranking.horizontalHeader()
        for col, width in [(1, 45), (2, 84), (3, 142)]:
            header.setSectionResizeMode(col, QHeaderView.Fixed)
            self.ranking.setColumnWidth(col, width)
        ranking.addWidget(self.ranking, 1)
        response = card(2, 1)
        self.response_note = _label("", "section")
        self.response_note.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        response.addWidget(self.response_note)
        self.response = _Table(["Beam (µm)", "Forecast", "Measured", "Error"])
        self.response.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.response.setAccessibleName("Predicted and measured first positive steering frame in micrometres")
        self.response.setToolTip("First positive steering frame, rising lens approach when applicable.\n"
                                 "Error = measured − forecast. A dash means no matching value.")
        self.response.verticalHeader().setDefaultSectionSize(20)
        self.response.setRowCount(3)
        self.response.setFrameShape(QFrame.NoFrame)
        header = self.response.horizontalHeader()
        header.setFixedHeight(max(24, header.sizeHint().height()))
        self.response.setFixedHeight(self.response.verticalHeader().length() + header.height())
        response.addWidget(self.response)
        graph = card(3, 1)
        line = QHBoxLayout()
        self.graph_title = _label("", "section")
        line.addWidget(self.graph_title)
        self.change = _label("", "metric")
        line.addWidget(self.change, 1, Qt.AlignRight)
        graph.addLayout(line)
        self.curve = _Convergence()
        graph.addWidget(self.curve, 1)

        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self.refresh)
        self.previous.clicked.connect(lambda: self.selector.setCurrentIndex(self.selector.currentIndex() - 1))
        self.next.clicked.connect(lambda: self.selector.setCurrentIndex(self.selector.currentIndex() + 1))
        self.selector.currentIndexChanged.connect(self._navigate)
        self.follow.toggled.connect(self._follow)
        self.stage.currentIndexChanged.connect(self._show_stage)
        self.ranking.currentCellChanged.connect(self._show_response)
        fit_dialog(self, 1080, 660)

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()
        self.timer.start()

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def _example(self):
        self.set_folder(EXAMPLE)
        self.follow.setChecked(False)
        self.selector.setCurrentIndex(0)

    def _browse(self):
        root = HERE / "runs" / "solutions" / "L3"
        if self.folder and self.folder != EXAMPLE:
            root = self.folder.parent
        selected = QFileDialog.getExistingDirectory(self, "Open L3 run", str(root))
        if selected:
            self.set_folder(selected)

    def set_folder(self, path):
        folder = Path(path) if path else None
        if folder != self.folder:
            self.folder, self._stamp = folder, None
            self.example.setVisible(folder is None)
            self.steps.clear()
            with QSignalBlocker(self.selector):
                self.selector.clear()
            self.body.hide()
            self.empty.show()
            self.empty.setText("Start an L3 solve or open a run folder containing policy.json.")
            self.status.clear()
            self.summary.clear()
            self.status.setToolTip(str(folder or ""))
            self.setWindowTitle("L3 decisions" + (f"  /  {folder.name}" if folder else ""))
            with QSignalBlocker(self.follow):
                self.follow.setChecked(True)
        self.refresh()

    def refresh(self):
        if self.folder is None:
            return
        path = self.folder / "policy.json"
        try:
            st = path.stat()
            stamp = st.st_mtime_ns, st.st_size
            if self._stamp == stamp:
                return
            report = json.loads(path.read_bytes())
            if not isinstance(report, dict):
                raise ValueError
        except (OSError, ValueError, RecursionError):
            self._stamp = None
            self.status.setText("Waiting for policy.json" + ("   ·   Showing last readable version" if self.steps else ""))
            self.empty.setText("No readable policy yet. This view updates automatically when decisions are saved.")
            return
        self._stamp = stamp
        self.fits = _fits(report)
        self.prior = {k: v for k, v in _sigmas(report.get("prior_sigma")).items() if v > 0}
        self.steps = _timeline(report, self.fits)
        shots = report.get("acquisitions")
        count = f"{shots} images" if _number(shots) else ""
        status = "   ·   ".join(str(v) for v in (report.get("profile"), count, report.get("status")) if v)
        self.status.setText(status)
        self.status.setToolTip(f"{self.folder}\n{status}")
        early = report.get("early")
        self.summary.clear()
        if isinstance(early, dict) and _number(early.get("saved_images")):
            saved, pairs = early["saved_images"], len(_records(early.get("selected")))
            total = pairs + int(saved / 2)
            text = f"C2 anchors   ·   {pairs}/{total} pairs"
            if shots != 0:
                text += f"   ·   {saved} fewer shots"
            self.summary.setText(text)
            skipped = [f"{c.get('label')}  ·  {c.get('reason')}" for c in _records(early.get("skipped"))]
            self.summary.setToolTip("Planned difference from Compact anchors only.\n"
                                    + str(early.get("stop_reason", "")) + "\n" + "\n".join(skipped))
        self.body.setVisible(bool(self.steps))
        self.empty.setVisible(not self.steps)
        if not self.steps:
            self.empty.setText("No decisions or completed fits have been recorded yet.")
            return
        projections = _projections(early) if not self.fits else {}
        kind = "Forecast" if projections else "Refits"
        self.graph_title.setText(f"{kind}   ·   mean σ / prior σ")
        self.curve.plot(self.fits or projections, self.prior, planned=bool(projections))
        points = self.curve.points
        self.change.setText((f"{points[0][1]:.2%} → " if len(points) > 1 else "")
                            + (f"{points[-1][1]:.2%}" if points else ""))
        key = self.selector.currentData()
        pinned = not self.follow.isChecked() and key in self.steps
        keys = list(self.steps)
        with QSignalBlocker(self.selector):
            self.selector.clear()
            for k, (caption, _, _) in self.steps.items():
                self.selector.addItem(caption, k)
            self.selector.setCurrentIndex(keys.index(key) if pinned else len(keys) - 1)
        self._show_step(preserve=self.selector.currentData() == key)

    def _navigate(self):
        self.follow.setChecked(False)
        self._show_step()

    def _follow(self, enabled):
        if enabled:
            with QSignalBlocker(self.selector):
                self.selector.setCurrentIndex(self.selector.count() - 1)
            self._show_step()

    def _show_step(self, preserve=False):
        index = self.selector.currentIndex()
        self.previous.setEnabled(index > 0)
        self.next.setEnabled(index + 1 < len(self.steps))
        key = self.selector.currentData()
        _, step, end = self.steps[key]
        if self.curve.planned and key[0] == 0 and key[1] < len(self.curve.points):
            self.curve.highlight = self.curve.points[key[1]][0]
        else:
            self.curve.highlight = end
        self.curve.update()
        self.stages = [("Before packet", _sigmas(step.get("sigma_before"))),
                       ("Predicted after packet", _sigmas(step.get("sigma_after")))]
        if end in self.fits:
            name = "First fit" if key[0] == 0 else "Round refit" if key[0] > 0 else "Fit"
            self.stages.append((f"{name}   ·   {end} images", self.fits[end]))
        current = self.stage.currentText() if preserve else ""
        with QSignalBlocker(self.stage):
            self.stage.clear()
            self.stage.addItems([name for name, values in self.stages if values])
            if current:
                self.stage.setCurrentText(current)
        self._show_stage()
        self._rank(step, self.ranking.currentRow() if preserve else -1)

    def _show_stage(self):
        stage = self.stage.currentText()
        values = dict(self.stages).get(stage, {})
        self.heat.populate(values, self.prior, self.stages)
        if self.prior:
            self.legend.setText(f"{len(values)} parameters   ·   σ / prior σ   ·   Teal <20%   ·   Amber ≥50%")
        else:
            self.legend.setText("Absolute σ   ·   Hover for values and units")
        if stage.startswith(("First fit", "Round refit", "Fit")):
            hint = "Refit includes all images through this checkpoint."
        elif self.selector.currentData()[1] > 1 or stage.startswith("Predicted"):
            hint = "Model forecast before the next refit."
        elif self.folder == EXAMPLE:
            hint = "Assumed illumination σ at 10% of prior. No measurements."
        elif self.selector.currentData()[0] == 0:
            hint = "C1/C2 fit + drift-conditioned optical prior."
        else:
            hint = "Hover over a cell to compare uncertainty by stage."
        self.context.setText(hint)
        self.context.setToolTip(hint)

    def _rank(self, step, current):
        def score(c):
            return c["score"] if _number(c.get("score")) else -1

        chosen = step.get("chosen")
        self.candidates = sorted(_records(step.get("candidates")), key=score, reverse=True)
        total = len(self.candidates)
        self.rank_note.setText(f"{total} candidates" if chosen else "Selected probes only" if total else "No probes")
        selected = 0
        with QSignalBlocker(self.ranking):
            self.ranking.clearContents()
            self.ranking.setRowCount(total)
            for i, c in enumerate(self.candidates):
                winner = chosen is not None and c.get("id") == chosen
                if winner:
                    selected = i
                label = c.get("label") or c.get("component") or "—"
                gain = f"{score(c):.4g}" if score(c) >= 0 else "—"
                reason = str(c.get("reason") or "—")
                if winner and not reason.startswith("Selected"):
                    reason = f"Selected · {reason}"
                for j, value in enumerate([label, c.get("frames", "—"), gain, reason]):
                    item = QTableWidgetItem(str(value))
                    if j in (1, 2):
                        item.setTextAlignment(Qt.AlignCenter)
                    if winner:
                        item.setBackground(QColor("#e3f3f1"))
                        item.setForeground(QColor("#075f59"))
                    item.setToolTip(f"{label}\n{reason}")
                    self.ranking.setItem(i, j, item)
            if total:
                if 0 <= current < total:
                    selected = current
                self.ranking.setCurrentCell(selected, 0)
                self.ranking.scrollToItem(self.ranking.item(selected, 0), QAbstractItemView.PositionAtTop)
        self._show_response(selected)

    def _show_response(self, row):
        c = self.candidates[row] if 0 <= row < len(self.candidates) else {}
        component = str(c.get("component", ""))
        name = NAMES.get(component, component)
        note = c.get("measurement_note") or c.get("label") or "No response recorded"
        title = "   ·   ".join(str(v) for v in (name, note) if v)
        self.response_note.setText(title)
        self.response_note.setToolTip(title)

        def value(field, i):
            v = c.get(field)
            return v[i] if isinstance(v, list) and len(v) == 3 and _number(v[i]) else None

        for i, axis in enumerate(["x", "y", "Radius"]):
            forecast, actual = value("predicted", i), value("measured", i)
            delta = actual - forecast if actual is not None and forecast is not None else None
            for j, v in enumerate([axis, forecast, actual, delta]):
                text = axis if j == 0 else "—" if v is None else f"{v:.6g}"
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                if j and v is not None:
                    item.setToolTip(f"{v:.9g} µm")
                self.response.setItem(i, j, item)
