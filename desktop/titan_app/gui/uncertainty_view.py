"""Inline fit uncertainty for the estimate and Free Control tables."""

from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QWidget


SIGMA_HINT = ("Current σ as a percentage of prior σ. Smaller means a tighter estimate. "
              "A tight estimate can still be biased. Hover for physical units.")
_COLORS = ("#c5eee5", "#dcf3ee", "#f0f5f7", "#fcebc8", "#fbd4a2")


def sigma_color(ratio):
    return _COLORS[sum(ratio >= t for t in (.05, .2, .5, .8))]


def sigma_text(ratio):
    if 0 < ratio < .1:
        return "<0.1%" if ratio < .001 else f"{ratio:.1%}"
    # Keep rounding from contradicting the two cutoffs printed in the legend.
    for threshold in (.2, .5):
        if threshold - .005 <= ratio < threshold:
            return f"<{threshold:.0%}"
    return f"{ratio:.0%}"


class _SigmaCell(QLabel):
    """Cover the step editor without writing to either spin box."""

    def __init__(self, step):
        super().__init__(step)
        self._hint = step.toolTip()
        self._read_only = step.isReadOnly()
        self._color = None
        self._percent = self._full = ""
        self.setTextFormat(Qt.PlainText)
        self.setAlignment(Qt.AlignCenter)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        step.setReadOnly(True)
        step.installEventFilter(self)
        self.setGeometry(step.rect())
        self.show()

    def eventFilter(self, step, event):
        if event.type() == QEvent.Resize:
            self.setGeometry(step.rect())
            self._fit_text()
        return False

    def _fit_text(self):
        # On a stacked Estimates row there is often room for both readings.
        fits = self.width() >= 84 and self.fontMetrics().horizontalAdvance(self._full) <= self.width() - 4
        self.setText(self._full if fits else self._percent)

    def display(self, sigma, ratio, hint):
        color = sigma_color(ratio) if ratio is not None else "#f2f4f6"
        if color != self._color:
            self._color = color
            self.setStyleSheet(f"QLabel {{ background: {color}; color: #173649; "
                               "border: 0; padding: 0; font-size: 11px; }")
        self._percent = sigma_text(ratio) if ratio is not None else "—"
        self._full = f"±{sigma:.3g}  ·  {self._percent}" if sigma is not None else "—"
        self._fit_text()
        self.setToolTip(hint)
        # The disabled editor or its line edit receives the help event.
        self.parentWidget().setToolTip(hint)

    def restore(self):
        step = self.parentWidget()
        step.removeEventFilter(self)
        step.setToolTip(self._hint)
        step.setReadOnly(self._read_only)
        self.hide()
        self.deleteLater()


class UncertaintyView(QWidget):
    """Show the current checkpoint automatically, with optional review after a fit."""

    def __init__(self, controls):
        super().__init__(controls.tabs)
        self.controls = controls
        self.cells = {}
        self._fit = None
        self._targets = set()
        self.toggle = QCheckBox("σ / prior")
        self.toggle.setObjectName("sigmaToggle")
        self.toggle.setToolTip(SIGMA_HINT + "\nUncheck to show manual steps.")
        self.toggle.toggled.connect(self._display)
        row = QHBoxLayout(self)
        row.setContentsMargins(2, 0, 6, 0)
        row.setSpacing(4)
        row.addWidget(self.toggle)
        for text, color in (("<20%", _COLORS[0]), ("≥50%", _COLORS[-1])):
            label = QLabel(text)
            label.setTextFormat(Qt.PlainText)
            label.setStyleSheet(f"background: {color}; color: #173649; border-radius: 3px; padding: 1px 4px;")
            label.setToolTip(SIGMA_HINT)
            row.addWidget(label)
        controls.tabs.setCornerWidget(self)
        controls.tabs.currentChanged.connect(self._visibility)
        self.hide()

    def _visibility(self):
        self.setVisible(self._fit is not None and
                        (self.controls.free or self.controls.tabs.currentIndex() == 3))

    def clear(self):
        if self._fit is None:
            return
        self.toggle.setChecked(False)
        self._fit = None
        self._targets.clear()
        self.hide()

    def set_fit(self, fit, targets, *, live):
        first = self._fit is None
        self._fit = fit
        self._targets = set(targets)
        self._visibility()
        if first and live:
            self.toggle.setChecked(True)
        elif self.toggle.isChecked():
            self._refresh()

    def _display(self, enabled):
        c = self.controls
        tables = (c.lenses, c.deflectors, c.apertures) if c.free else (c.params,)
        for table in tables:
            table.set_uncertainty(enabled)
        if enabled:
            self._refresh()
        else:
            for cell in self.cells.values():
                cell.restore()
            self.cells.clear()

    def _refresh(self):
        fit = self._fit
        for axis, field in self.controls.parameters.items():
            if axis not in self.cells:
                self.cells[axis] = _SigmaCell(field.step_box)
            name, unit, prior = self.controls.uncertainty_reference(axis)
            sigma = fit.sigmas.get(axis) if axis in self._targets else None
            ratio = None
            if sigma is None:
                detail = "No σ available" if axis in self._targets else "Fixed in this challenge"
            else:
                ratio = sigma / prior
                detail = (f"σ   {sigma:.6g} {unit}   ·   {sigma_text(ratio)} of prior\n"
                          f"Prior σ   {prior:.6g} {unit}")
                if fit.stage == "Match trial":
                    detail += "\nσ carried over from the fit"
            self.cells[axis].display(sigma, ratio, f"{name}   ·   {fit.stage}\n{detail}")
