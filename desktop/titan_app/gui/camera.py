"""BM-Ceta readout with display-only contrast and raw pixel inspection."""

from math import isfinite

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import (
    QBoxLayout, QFrame, QGraphicsScene, QGraphicsView, QGridLayout, QHBoxLayout, QLabel,
    QPushButton, QSizePolicy, QStackedLayout, QVBoxLayout, QWidget,
)

from titan_app.gui.controls import Choice, Number, StepSize
from titan_app.free_preview import comparison_region
from titan_app.titan import BINNING, BINNINGS, EXPOSURE_MS


def _nonnegative(value):
    """Distinguish missing or invalid dose metadata from a genuine zero."""
    if value is None:
        return None
    value = float(value)
    return value if isfinite(value) and value >= 0 else None


def preview(raw, *, white=None):
    """Map sparse counts to an 8-bit display buffer without modifying the frame."""
    if white is not None:
        # Linked viewers use one logarithmic transfer function in raw counts.
        # Work in strips to keep paired full-sensor displays inexpensive.
        result = np.empty(raw.shape, np.uint8)
        for y in range(0, len(raw), 128):
            values = raw[y:y+128].astype(np.float32)
            values *= 255. / white
            np.log1p(values, out=values)
            values *= 255. / np.log(256.)
            result[y:y+128] = np.rint(values)
        return result
    positive = raw[raw > 0]
    if not positive.size:
        return np.zeros(raw.shape, np.uint8)
    white = max(1.0, float(np.percentile(positive, 99.8)))
    pixels = raw.astype(np.float32)
    pixels /= white
    np.minimum(pixels, 1, out=pixels)
    np.sqrt(pixels, out=pixels)
    return (pixels * 255).astype(np.uint8)


def _thumbnail(raw):
    """Pool before contrast mapping so a sparse spot survives even at binning 1."""
    h, w = raw.shape
    # The detector produces square, power-of-two frames up to 4096 px.
    block = max(h, w) // 512
    if block <= 1:
        return raw
    rows = raw.reshape(h // block, block, w).max(axis=1)
    return rows.reshape(h // block, w // block, block).max(axis=2)


class Viewer(QGraphicsView):
    readout = Signal(str)
    hint = "Wheel to zoom   ·   Drag to pan"

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.item = self.scene().addPixmap(QPixmap())
        self.setBackgroundBrush(QColor("#0c131a"))
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMinimumSize(210, 180)
        self.raw = None
        self._peer = self._white = None
        self.zoom = 0

    def share_scale(self, peer):
        """Keep two count images on one scale, also when only one is replaced."""
        self._peer, peer._peer = peer, self

    def _draw(self, white):
        self._white = white
        pixels = preview(self.raw, white=white)
        h, w = pixels.shape
        image = QImage(pixels.data, w, h, pixels.strides[0], QImage.Format_Grayscale8)
        self.item.setPixmap(QPixmap.fromImage(image))
        self.setSceneRect(self.item.boundingRect())
        if white is not None:
            self.setToolTip(f"Shared logarithmic scale from 0 to {white:,} counts per pixel.")

    def display(self, raw):
        keep_view = self.zoom and self.raw is not None and raw.shape == self.raw.shape
        self.raw = raw
        self._peak = int(raw.max(initial=0))
        peer = self._peer
        if peer is None:
            self._draw(None)
        else:
            white = max(1, self._peak, peer._peak if peer.raw is not None else 0)
            self._draw(white)
            if peer.raw is not None and peer._white != white:
                peer._draw(white)
        if keep_view:
            self.readout.emit(self.hint if raw.any() else "No detected electrons")
        else:
            self.fit()

    def fit(self):
        self.zoom = 0
        if self.raw is not None:
            self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)
            self._interpolation()
            self.readout.emit(self.hint if self.raw.any() else "No detected electrons")

    def _interpolation(self):
        mode = Qt.FastTransformation if self.transform().m11() >= 1 else Qt.SmoothTransformation
        self.item.setTransformationMode(mode)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.zoom == 0:
            self.fit()

    def wheelEvent(self, event):
        if self.raw is None or not event.angleDelta().y():
            return
        step = 1 if event.angleDelta().y() > 0 else -1
        if self.zoom + step <= 0:
            self.fit()
        elif self.zoom + step <= 22:
            self.zoom += step
            self.scale(1.25 ** step, 1.25 ** step)
            self._interpolation()
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self.fit()

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        pos = self.mapToScene(event.position().toPoint())
        if self.raw is not None and self.sceneRect().contains(pos):
            col, row = int(pos.x()), int(pos.y())
            if 0 <= row < self.raw.shape[0] and 0 <= col < self.raw.shape[1]:
                self.readout.emit(f"Col {col}    Row {row}    {self.raw[row, col]:,} counts")
                return
        self.readout.emit(self.hint)

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.readout.emit(self.hint)


def frame_comparison(left, right):
    """Zoom both detectors about a shared center. Never align the beams independently."""
    y, x, width = comparison_region(left.raw, right.raw)
    for view in (left, right):
        view.fit()
    if width == left.raw.shape[0]:
        return
    scale = min(min(v.viewport().width(), v.viewport().height()) - 4 for v in (left, right)) / width
    if scale <= 0:
        return
    for view in (left, right):
        factor = scale / view.transform().m11()
        view.scale(factor, factor)
        view.zoom = int(np.clip(np.rint(np.log(factor) / np.log(1.25)), 1, 22))
        view.centerOn(x + width / 2, y + width / 2)
        view._interpolation()
        view.readout.emit(f"Matched view   ·   {width} × {width} px   ·   Fit for full frame")


class Camera(QFrame):
    edited = Signal()
    acquire_requested = Signal()

    def __init__(self, free=False):
        super().__init__()
        self.free = free
        self.setObjectName("card")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.setSpacing(0)
        panel = QFrame()
        panel.setObjectName("detector")
        screen = QVBoxLayout(panel)
        screen.setContentsMargins(0, 0, 0, 0)
        screen.setSpacing(0)
        self.views = QStackedLayout()
        screen.addLayout(self.views, 1)
        self.viewer = Viewer()
        self.views.addWidget(self.viewer)
        # Keep the full-resolution viewer, its zoom and its pixel readout intact.
        self.live_view = Viewer()
        self.live_view.setMinimumSize(0, 0)
        self.live_view.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.views.addWidget(self.live_view)
        self._live_key = None
        self.frame_strip = QWidget()
        self.frame_strip.setObjectName("frameStrip")
        strip = QHBoxLayout(self.frame_strip)
        strip.setContentsMargins(4, 1, 4, 1)
        strip.setSpacing(4)
        screen.addWidget(self.frame_strip)
        self.frame_strip.hide()
        self._strip_fields = []
        bar = self.readout_bar = QHBoxLayout()
        bar.setContentsMargins(12, 4, 6, 4)
        self.cursor = QLabel(self.viewer.hint)
        self.cursor.setObjectName("cursor")
        self.cursor.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.viewer.readout.connect(self.cursor.setText)
        bar.addWidget(self.cursor, 1)
        self.live_label = QLabel()
        self.live_label.setObjectName("liveReadout")
        self.live_label.setToolTip(
            "Images and statistics update together. Solver readings are temporary. "
            "Turn off Live preview to inspect the previous image.")
        self.live_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.live_label.hide()
        bar.addWidget(self.live_label, 1)
        fit = self.fit_button = QPushButton("Fit")
        fit.setObjectName("fit")
        fit.clicked.connect(self.viewer.fit)
        bar.addWidget(fit)
        screen.addLayout(bar)
        layout.addWidget(panel, 5)

        options = self.options = QBoxLayout(QBoxLayout.TopToBottom)
        options.setContentsMargins(18, 14, 18, 16)
        options.setSpacing(8)
        head = QHBoxLayout()
        label = QLabel("BM-Ceta")
        label.setObjectName("heading")
        head.addWidget(label)
        head.addStretch()
        self.seed = QLabel("Free model" if free else "Seed  —")
        self.seed.setObjectName("badge")
        head.addWidget(self.seed)
        stats = self.stats = QVBoxLayout()
        stats.setSpacing(8)
        stats.addLayout(head)
        self.values = {}
        grid = self.readings = QGridLayout()
        grid.setVerticalSpacing(3)
        grid.setHorizontalSpacing(12)
        counts = ("Acquisitions",) if free else ("Acquisitions", "Remaining")
        labels = {"Beam current": "C2 current", "Electrons": "C2 electrons", "Caught (%)": "Sensor / C2",
                  "Last exposure": "Frame exposure"}
        if free:
            labels["Acquisitions"] = "Simulations"
        hints = {
            "Beam current": "API beam current through the C2 aperture, before the specimen.",
            "Electrons": "Expected electrons through the C2 aperture during this exposure, before the specimen.",
            "Sensor counts": "Sum of raw counts over the full sensor, including pixels outside the displayed view.",
            "Caught (%)": "Full sensor counts divided by expected C2 electrons. This includes specimen losses "
                          "and finite sensor coverage. Sampling noise can give values above 100%.",
        }
        self.frame_details = []
        for i, name in enumerate((*counts, "Image size", "Pixel pitch", "Beam current", "Electrons",
                                  "Sensor counts", "Counts / ms", "Caught (%)", "Last exposure")):
            label = QLabel(labels.get(name, name))
            label.setObjectName("muted")
            grid.addWidget(label, i, 0)
            value = QLabel("—")
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            if name == "Remaining":
                value.setObjectName("status")
                value.setToolTip("Exposures left under the API budget. Unlimited means no budget was reported.")
            if name in hints:
                hint = hints[name]
                if free and name in ("Beam current", "Electrons"):
                    hint += " Free Control uses its own reference current, which can differ from the challenge."
                label.setToolTip(hint)
                value.setToolTip(hint)
            if name in ("Counts / ms", "Last exposure", "Pixel pitch"):
                self.frame_details.extend((label, value))
            if name in ("Image size", "Pixel pitch", "Last exposure"):
                value.setAccessibleName(label.text())
                self._strip_fields.append((i, label, value))
            grid.addWidget(value, i, 1)
            self.values[name] = value
        stats.addLayout(grid, 1)
        options.addLayout(stats, 1)
        actions = self.actions = QVBoxLayout()
        actions.setSpacing(8)
        actions.addStretch()
        settings = self.settings = QGridLayout()
        settings.setHorizontalSpacing(5)
        settings.setVerticalSpacing(5)
        settings.addWidget(QLabel("Exposure (ms)"), 0, 0)
        settings.addWidget(QLabel("Step"), 0, 1)
        settings.addWidget(QLabel("Binning"), 0, 2)
        self.exposure = Number(0.001, 1_000_000, 1, 3, EXPOSURE_MS)
        self.exposure.setToolTip(f"Exposure   ·   GUI range   {self.exposure.minimum():g} to "
                                 f"{self.exposure.maximum():.10g} ms")
        self.exposure.valueChanged.connect(self.edited)
        self.exposure.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        settings.addWidget(self.exposure, 1, 0)
        settings.addWidget(StepSize(self.exposure, "Exposure (ms)"), 1, 1)
        self.binning = Choice(wheel=True)
        self.binning.setToolTip("Available binning   " + ", ".join(str(b) for b in BINNINGS))
        for factor in BINNINGS:
            self.binning.addItem(f"{factor} × {factor}", factor)
        self.binning.setCurrentIndex(self.binning.findData(BINNING))
        self.binning.currentIndexChanged.connect(self.edited)
        settings.addWidget(self.binning, 1, 2)
        settings.setColumnMinimumWidth(0, 86)
        settings.setColumnMinimumWidth(1, 52)
        settings.setColumnStretch(0, 5)
        settings.setColumnStretch(1, 3)
        settings.setColumnStretch(2, 4)
        actions.addLayout(settings)
        self.acquire = QPushButton("Simulate image" if free else "Acquire image")
        self.acquire.setObjectName("primary")
        if free:
            self.acquire.setToolTip("Simulate this column without a challenge acquisition (Ctrl+Shift+Enter).")
            self.acquire.setShortcut("Ctrl+Shift+Return")
        else:
            self.acquire.setToolTip("Apply the current commands and record one frame (Ctrl+Enter).")
            self.acquire.setShortcut("Ctrl+Return")
        self.acquire.clicked.connect(self.acquire_requested)
        actions.addWidget(self.acquire)
        actions.addStretch()
        options.addLayout(actions)
        layout.addLayout(options, 3)

    def show_live(self, number, shot, *, reference=False):
        if reference and self._live_key == (number, reference):
            return  # Consecutive trials often share the same reference.
        self.live_view.display(_thumbnail(shot["image"]))
        if self._live_key is None:
            # The challenge budget keeps advancing even while a reference is shown.
            self._saved_readings = {k: v.text() for k, v in self.values.items()
                                    if self.free or k not in ("Acquisitions", "Remaining")}
            self._saved_details = self.values["Counts / ms"].toolTip()
        self._live_key = number, reference
        if self.free:
            self.values["Acquisitions"].setText(f"{number} (run)")
        self._show_readings(shot)
        self.views.setCurrentWidget(self.live_view)
        self.cursor.hide()
        kind = "Reference" if reference else "Live simulation" if self.free else "Live acquisition"
        self.live_label.setText(f"{kind}   ·   #{number}")
        self.live_label.show()
        self.fit_button.setEnabled(False)

    def clear_live(self):
        if self._live_key is None:
            return
        self._live_key = None
        self.views.setCurrentWidget(self.viewer)
        for key, text in self._saved_readings.items():
            self.values[key].setText(text)
        for widget in self.frame_details:
            widget.setToolTip(self._saved_details)
        self.live_view.raw = None
        self.live_view.item.setPixmap(QPixmap())
        self.live_label.clear()
        self.live_label.hide()
        self.cursor.show()
        self.fit_button.setEnabled(True)

    def set_density(self, compact, single):
        # Put the three unit-labelled values under the image on laptop split
        # screens. This leaves room for all lens rows and the full dose readout.
        use_strip = compact and not single
        if use_strip == self.frame_strip.isHidden():
            for row, label, value in self._strip_fields:
                label.setVisible(not use_strip)
                if use_strip:
                    self.frame_strip.layout().addWidget(value, 1, Qt.AlignCenter)
                else:
                    self.readings.addWidget(value, row, 1)
                value.show()
            self.frame_strip.setVisible(use_strip)
        # In a single wide pane the exposure controls can sit beside the
        # readouts, freeing vertical space for the parameter table.
        self.options.setDirection(QBoxLayout.LeftToRight if single else QBoxLayout.TopToBottom)
        self.options.setContentsMargins(*((9, 5, 9, 5) if compact else (18, 14, 18, 16)))
        self.options.setSpacing(16 if single else 4 if compact else 8)
        self.stats.setSpacing(3 if compact else 8)
        self.actions.setSpacing(5 if compact else 8)
        self.settings.setVerticalSpacing(2 if compact else 5)
        self.readings.setVerticalSpacing(0 if compact else 3)
        self.viewer.setMinimumSize(180 if compact else 210, 140 if single else 180)
        self.readout_bar.setContentsMargins(*((6, 2, 5, 2) if compact else (12, 4, 6, 4)))

    def set_commands(self, commands):
        self.exposure.setValue(commands.exposure_ms)
        self.binning.setCurrentIndex(self.binning.findData(commands.binning))

    def show_counter(self, counter):
        """Update live usage independently of the most recently displayed image."""
        if counter is None:
            used, remaining = "Unknown", "-"
        elif counter.limit is None:
            used, remaining = str(counter.used), "Unlimited"
        else:
            used, remaining = f"{counter.used} / {counter.limit}", str(counter.remaining)
        self.values["Acquisitions"].setText(used)
        self.values["Remaining"].setText(remaining)

    def _show_rate(self, shot, counts, commands):
        """Use the displayed frame's exposure and binned pitch, independent of pending edits."""
        raw = shot["image"]
        seconds = _nonnegative(shot.get("exposure_s"))
        ms = seconds * 1000 if seconds is not None else _nonnegative(getattr(commands, "exposure_ms", None))
        factor = shot.get("binning", getattr(commands, "binning", None))
        pitch = _nonnegative(shot.get("pixel_size_m"))
        peak = int(raw.max(initial=0))
        duration = f"{ms:g} ms" if ms else "-"
        self.values["Last exposure"].setText(duration)
        self.values["Counts / ms"].setText(f"{counts / ms:,.8g}" if ms else "-")
        self.values["Pixel pitch"].setText(f"{pitch * 1e6:g} µm" if pitch else "-")
        lines = [
            "Full sensor counts per millisecond of frame exposure.",
            f"Frame exposure   {duration}",
            f"Binning   {factor} × {factor}" if factor else "Binning   -",
            f"Peak binned pixel   {peak:,} counts",
        ]
        if pitch:
            h, w = raw.shape
            # The API already includes binning in pixel_size_m. Do not apply it a second time.
            lines.append(f"Detector field of view   {w * pitch * 1e3:g} × {h * pitch * 1e3:g} mm")
            if ms:
                density = peak / (ms * (pitch * 1e6) ** 2)
                lines.append(f"Peak density   {density:.7g} counts / (ms × µm²)")
        tip = "\n".join(lines)
        for widget in self.frame_details:
            widget.setToolTip(tip)

    def display(self, frame):
        shot = frame.shot
        self.viewer.display(shot["image"])
        if not self.free:
            self.seed.setText(f"{frame.level}  ·  Seed {frame.seed}")
        if self.free:
            self.values["Acquisitions"].setText(str(frame.count))
        self._show_readings(shot, frame.commands)

    def _show_readings(self, shot, commands=None):
        # Always use full detector data, even when displaying a pooled preview.
        h, w = shot["image"].shape
        self.values["Image size"].setText(f"{w} × {h} px")
        current = _nonnegative(shot.get("beam_current_A"))
        dose = _nonnegative(shot.get("electrons"))
        counts = int(shot["image"].sum(dtype=np.uint64))
        self.values["Beam current"].setText("-" if current is None else f"{current * 1e9:.5g} nA")
        dose_text = "-" if dose is None else format(dose, ",.0f" if dose >= 1e6 else ",.7g")
        self.values["Electrons"].setText(dose_text)
        self.values["Sensor counts"].setText(f"{counts:,}")
        caught = 100 * counts / dose if dose else None
        self.values["Caught (%)"].setText("-" if caught is None else f"{caught:.7g}%")
        self._show_rate(shot, counts, commands)
