"""Controls and level-specific parameter tables for the Titan column."""

from collections import Counter
from functools import lru_cache

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDoubleSpinBox, QFrame, QHBoxLayout,
    QHeaderView, QLabel, QPushButton, QTabWidget, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget, QGridLayout, QLayout, QScrollArea, QSizePolicy, QSpinBox,
)

from titan_app.environment import configure
from titan_app.titan import Commands, DEFAULT_LEVEL, is_practice
from titan_app.workflows.scan import HT
from titan_app.gui.uncertainty_view import SIGMA_HINT, UncertaintyView


NAMES = {
    "c1_lens": "C1", "c2_lens": "C2", "c3_lens": "C3",
    "mini_condenser": "Mini-condenser", "objective_lens": "Objective",
    "diffraction_lens": "Diffraction", "intermediate_lens": "Intermediate",
    "projector_lens_1": "Projector 1", "projector_lens_2": "Projector 2",
    "gun_deflector": "Gun", "beam_deflector_upper": "Beam upper",
    "beam_deflector_lower": "Beam lower", "image_deflector_upper": "Image upper",
    "image_deflector_lower": "Image lower", "c2_aperture": "C2 aperture",
    "objective_aperture": "Objective", "sa_aperture": "Selected area",
}

# Display order, labels, units, step sizes and decimal places for local estimates.
PARAMETERS = {
    "z_mm": ("Position z", "mm", 0.1, 5),
    "half_width_mm": ("Half-width", "mm", 0.01, 6),
    "gain": ("Lens gain", "×", 0.001, 7),
    "hysteresis": ("Hysteresis", "fraction", 0.0001, 8),
    "gain_mT_per_unit": ("Coil gain", "mT/unit", 0.001, 7),
    "rotation_deg": ("Rotation", "°", 0.1, 5),
}

ESTIMATE_RANGES = {"rotation_deg": (-360, 360), "hysteresis": (-1, 1)}
LENS_STEP = 0.001
COIL_STEP = 0.01


def design_steps(design, existing, *, linked_lenses=False):
    """Fill in steps for fields not yet drawn when the first frame is saved."""
    defaults = design["defaults"]
    sizes = {} if linked_lenses else {f"{name}.excitation": LENS_STEP for name in defaults.lenses}
    sizes.update({f"{name}.{xy}": COIL_STEP for name in defaults.deflectors for xy in ("x", "y")})
    sizes.update({f"{name}.{k}": PARAMETERS[k][2] for name, keys in design["hidden"].items() for k in keys})
    sizes.update({k: v for k, v in existing.items()
                  if k in sizes or k.startswith(("camera.", "session.", "high_tension."))})
    return sizes


def initial_estimate(ref, key):
    # L3 includes hysteresis in hidden_parameters() but omits it from nominal().
    return ref.get(key, 0.0) if key == "hysteresis" else ref[key]


@lru_cache(maxsize=1)
def _prior_scale():
    # Load the public scoring helper only when a column has been loaded.
    configure()
    from mlm3.column_oracle.score import prior_sigma
    return prior_sigma


def physical_hint(level, name, key, ref, hidden):
    """Describe the public distribution, independently of truth and the entered estimate."""
    label, unit = PARAMETERS[key][:2]
    center = initial_estimate(ref, key)
    lines = [f"{NAMES[name]}   ·   {label}   ·   {level}"]
    if not hidden:
        lines.append(f"Fixed in {level} at {center:.10g} {unit}")
    elif key == "hysteresis":
        # The actual L3 draw is uniform. The scoring scale is not its bound.
        lines.extend(["Possible range   [0.0005, 0.005)  fraction",
                      "Uniform from 0.05% up to 0.5% (exclusive)"])
    else:
        sigma = _prior_scale()(key, ref)
        half_span = 2.5 * sigma
        lines.extend([f"Possible range   {center - half_span:.10g} to {center + half_span:.10g} {unit}",
                      f"Nominal   {center:.10g} {unit}     ·     1σ   {sigma:.10g} {unit}",
                      f"Truncated at ±2.5σ  (±{half_span:.10g} {unit})"])
    if key == "gain" and ref.get("peak_field_T_at_1") is not None:
        lines.append(f"Peak field at unit gain and excitation   {ref['peak_field_T_at_1']:.8g} T")
    return "\n".join(lines)


def reference_item(text, hint):
    item = QTableWidgetItem(text)
    item.setToolTip(hint)
    return item


class Number(QDoubleSpinBox):
    def __init__(self, low, high, step, decimals, value):
        super().__init__()
        self._manual = False
        self._full_value = None
        self._hint = ""
        self.setDecimals(decimals)
        self.setRange(low, high)
        self.setSingleStep(step)
        self.setValue(value)
        self.valueChanged.connect(self._discard_precision)
        self.setAlignment(Qt.AlignRight)
        self.setKeyboardTracking(False)
        self.setFocusPolicy(Qt.StrongFocus)

    def setToolTip(self, text):
        self._hint = text
        if self._full_value is not None:
            text += f"\nApplied value   {self._full_value!r}"
        super().setToolTip(text)
        self.lineEdit().setToolTip(text)

    def _discard_precision(self):
        if self._full_value is not None:
            self._full_value = None
            self.setToolTip(self._hint)

    def set_input_value(self, value):
        """Preserve exact fitted inputs until the user edits this field."""
        self.setValue(value)
        keep = self.minimum() <= value <= self.maximum() and self.value() != value
        self._full_value = float(value) if keep else None
        self.setToolTip(self._hint)

    def input_value(self):
        return self.value() if self._full_value is None else self._full_value

    def set_manual_step(self, step):
        """Opt in only on manual controls. Scan tables can still scroll over numbers."""
        precision = self.decimals()
        delta = max(10.0 ** -precision, round(step, precision))
        self.setSingleStep(min(delta, self.maximum() - self.minimum()))
        self._manual = True

    def textFromValue(self, value):
        # Keep the configured input precision without padding the display with zeros.
        text = super().textFromValue(value)
        if "." in text:
            text = text.rstrip("0")
            if text.endswith("."):
                text += "0"
        return text

    def wheelEvent(self, event):
        if self._manual and self.isEnabled() and not self.isReadOnly():
            # Qt accumulates partial wheel detents and applies singleStep per notch.
            super().wheelEvent(event)
        else:
            event.ignore()


class StepSize(Number):
    """An adjacent, independently editable wheel increment for one manual input."""

    def __init__(self, field, label, *, inline=False):
        integer = isinstance(field, QSpinBox)
        decimals = 0 if integer else field.decimals()
        limit = min(2_147_483_647, field.maximum() - field.minimum())
        super().__init__(10.0 ** -decimals, limit, 1, decimals, field.singleStep())
        self.setObjectName("axisStep")
        self.setAccessibleName(f"{label} step size")
        self.setToolTip(f"Step size for {label}\nStep range   {self.minimum():.10g} to {self.maximum():.10g}"
                        "\nType a value or scroll here to multiply or divide by 10.")
        self.setAlignment(Qt.AlignCenter)
        self.setButtonSymbols(QDoubleSpinBox.NoButtons)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.set_manual_step(self.minimum())
        if inline:
            self.setPrefix("Δ ")
            self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            self.setFixedWidth(52 if integer else 63)
        if integer:
            self.valueChanged.connect(lambda step: field.setSingleStep(int(step)))
        else:
            field.set_manual_step(self.value())
            self.valueChanged.connect(field.set_manual_step)
        field.step_box = self

    def stepBy(self, steps):
        self.setValue(self.value() * 10.0 ** max(-12, min(12, steps)))


class Choice(QComboBox):
    def __init__(self, *, wheel=False):
        super().__init__()
        self._wheel = wheel

    def wheelEvent(self, event):
        if self._wheel and self.isEnabled():
            super().wheelEvent(event)
        else:
            event.ignore()


class Table(QTableWidget):
    def __init__(self, labels, widths):
        super().__init__(0, len(labels))
        self.setHorizontalHeaderLabels(labels)
        self.setShowGrid(False)
        self.setSelectionMode(QAbstractItemView.NoSelection)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setFrameShape(QFrame.NoFrame)
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(34)
        self.horizontalHeaderItem(0).setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        header = self.horizontalHeader()
        header.setSectionsClickable(False)
        header.setMinimumHeight(32)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setMinimumSectionSize(48)
        self.widths = widths
        for index, width in enumerate(widths, start=1):
            self.setColumnWidth(index, width)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._resize_columns(self.viewport().width())

    def _resize_columns(self, available):
        # Keep names legible on narrow screens and share surplus width.
        extra = max(0, available - sum(self.widths) - 150)
        for index, width in enumerate(self.widths, start=1):
            self.setColumnWidth(index, width + extra // (len(self.widths) + 1))

    def row(self, name, *cells):
        row = self.rowCount()
        self.insertRow(row)
        for col, value in enumerate((NAMES.get(name, name), *cells)):
            if isinstance(value, QWidget):
                self.setCellWidget(row, col, value)
                continue
            item = value if isinstance(value, QTableWidgetItem) else QTableWidgetItem(str(value))
            item.setTextAlignment(Qt.AlignCenter if col else Qt.AlignVCenter | Qt.AlignLeft)
            if col == 0:
                item.setToolTip(name)
            self.setItem(row, col, item)
        return row


class ParameterTable(Table):
    """Insert a Step column immediately after each editable column."""

    # Reserve more space for fine steps such as 0.0001 than for 0.1.
    # Each entry is (value width, step width, short caption).
    SMALL = {
        "Excitation": (56, 40, "Excit."),
        "X (units)": (55, 33, "X"),
        "Y (units)": (55, 33, "Y"),
        "z (mm)": (69, 27, "z (mm)"),
        "Half-width": (63, 33, "Half (mm)"),
        "Half-width (mm)": (72, 0, "Half (mm)"),
        "Gain (×)": (63, 39, "Gain (×)"),
        "Hyst.": (69, 44, "Hyst."),
        "mT/unit": (63, 40, "mT/unit"),
        "Angle (°)": (62, 28, "Angle (°)"),
    }

    def __init__(self, labels, widths, steps, *, compact=False):
        columns, sizes = [labels[0]], []
        self._small_widths = [104]
        self._short = [labels[0]]
        self._condensed = None
        self._sigma_columns = set()
        self._show_sigma = False
        self.steps = steps
        self.labels = labels
        self.compact = compact
        for col, (label, width) in enumerate(zip(labels[1:], widths), 1):
            columns.append(label)
            sizes.append(width)
            value, delta, short = self.SMALL.get(label, (width, steps.get(col, 0), label))
            self._small_widths.append(min(width, value))
            self._short.append(short)
            if col in steps:
                if label not in ("Excitation", "X (units)", "Y (units)"):
                    self._sigma_columns.add(len(columns))
                columns.append("Step")
                sizes.append(steps[col])
                self._small_widths.append(delta)
                self._short.append("Δ")
        super().__init__(columns, sizes)
        self._titles = columns
        self.setObjectName("manualTable")
        # Let Qt finish inserting cells and updating scrollbars before fitting.
        self._row_timer = QTimer(self, singleShot=True)
        self._row_timer.timeout.connect(self._fit_rows)
        self.verticalHeader().sectionCountChanged.connect(lambda: self._row_timer.start())
        self.horizontalHeader().setMinimumSectionSize(26)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.setColumnWidth(0, 104)
        for i, title in enumerate(columns):
            if title == "Step":
                self.horizontalHeaderItem(i).setToolTip(f"Step size for {columns[i - 1]}")
            elif title != self._short[i]:
                self.horizontalHeaderItem(i).setToolTip(title)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._row_timer.start()

    def _fit_rows(self):
        count = self.rowCount()
        if not count:
            return
        # Keep a full line of text, the spin box frame and a gap between rows.
        minimum = max(23, self.fontMetrics().height() + 6)
        header = self.horizontalHeader()
        caption = max(24, min(32, self.height() - count * (minimum + 1)))
        if header.minimumHeight() != caption:
            header.setMinimumHeight(caption)
            self.updateGeometries()
        rows = self.verticalHeader()
        height = max(minimum, min(34, self.viewport().height() // count))
        if rows.defaultSectionSize() != height:
            rows.setDefaultSectionSize(height)
            self.updateGeometries()

    def set_uncertainty(self, enabled):
        if enabled == self._show_sigma:
            return
        self._show_sigma = enabled
        self._condensed = None
        for i in self._sigma_columns:
            hint = SIGMA_HINT if enabled else f"Step size for {self._titles[i - 1]}"
            self.horizontalHeaderItem(i).setToolTip(hint)
        self._resize_columns(self.viewport().width())

    def _resize_columns(self, available):
        preferred = [104, *self.widths]
        condensed = available < sum(preferred)
        if condensed != self._condensed:
            self._condensed = condensed
            for i, title in enumerate(self._short if condensed else self._titles):
                if self._show_sigma and i in self._sigma_columns:
                    title = "σ%"
                self.horizontalHeaderItem(i).setText(title)
        if condensed:
            # Interpolate towards the legible minima, using the viewport
            # (which already excludes any vertical scrollbar).
            minimum = self._small_widths.copy()
            if self._show_sigma:
                # Reserve room for 100% without adding any width to the table.
                for i in self._sigma_columns:
                    minimum[i - 1] += minimum[i] - 37
                    minimum[i] = 37
            spare = max(0, available - sum(minimum))
            span = max(1, sum(preferred) - sum(minimum))
            sizes = [lo + (hi - lo) * spare // span for lo, hi in zip(minimum, preferred)]
        else:
            extra = max(0, available - sum(self.widths) - 150) // len(preferred)
            sizes = [width + extra for width in preferred]
        sizes[0] += max(0, available - sum(sizes))
        for i, width in enumerate(sizes):
            if self.columnWidth(i) != width:
                self.setColumnWidth(i, width)

    def row(self, name, *cells):
        entries = []
        for col, cell in enumerate(cells, 1):
            entries.append(cell)
            if col in self.steps:
                if not isinstance(cell, Number):
                    entries.append("—")
                    continue
                if self.compact:
                    cell.setButtonSymbols(QDoubleSpinBox.NoButtons)
                    cell.setAlignment(Qt.AlignCenter)
                entries.append(StepSize(cell, f"{NAMES.get(name, name)} {self.labels[col]}"))
        return super().row(name, *entries)


def parameter_box(name, key, ref):
    label, unit, step, decimals = PARAMETERS[key]
    limits = ESTIMATE_RANGES.get(key, (0, 10000))
    value = initial_estimate(ref, key)
    box = Number(*limits, step, decimals, value)
    box.setAlignment(Qt.AlignCenter)
    box.setAccessibleName(f"{NAMES[name]} {label} ({unit})")
    box.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
    return box


class EstimateGrid(QScrollArea):
    """A separate horizontal row per component, with units in each group header."""

    TITLES = {"lens": "Lens", "deflector": "Deflector", "aperture": "Aperture"}
    HEADERS = {"z_mm": "z (mm)", "half_width_mm": "Half-width (mm)", "gain": "Gain (×)",
               "hysteresis": "Hysteresis", "gain_mT_per_unit": "Gain (mT/unit)",
               "rotation_deg": "Rotation (°)"}

    def __init__(self):
        super().__init__()
        self.setFrameShape(QFrame.NoFrame)
        self.setWidgetResizable(True)
        self.rows = {}
        self.truth_labels = {}
        self._groups = []

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_groups()

    def set_uncertainty(self, enabled):
        # Keep both layouts current while the user resizes a running solve.
        for _, captions, rows in self._groups:
            for label in [*captions, *(row[1] for row in rows)]:
                label.setText("σ%" if enabled else "Step")
                label.setToolTip(SIGMA_HINT if enabled else "")

    def _fit_groups(self):
        # Keep the same spin boxes and signals when a group changes layout.
        # In narrow panes a Step row frees a full column per physical quantity.
        # Allow about three stacked groups before adding back extra padding.
        height = max(21, self.fontMetrics().height() + 4, min(25, self.viewport().height() // 11))
        for header, captions, rows in self._groups:
            stacked = self.viewport().width() < 180 + 155 * len(captions)
            rearrange = captions and stacked != captions[0].isHidden()
            if not rearrange and header.rowMinimumHeight(0) == height - 2:
                continue
            header.setRowMinimumHeight(0, height - 2)
            for line, _, _ in rows:
                line.setRowMinimumHeight(1, height)
                line.setRowMinimumHeight(2, height if stacked else 0)
            if not rearrange:
                continue
            for caption in captions:
                caption.setVisible(not stacked)
            for line, step_label, steps in rows:
                step_label.setVisible(stacked)
                for col, step in steps:
                    line.removeWidget(step)
                    line.addWidget(step, 2 if stacked else 1, col if stacked else col + 1)
            for line in [header, *(row[0] for row in rows)]:
                for col in range(3, 2 + 2 * len(captions), 2):
                    line.setColumnMinimumWidth(col, 0 if stacked else 58)
                    line.setColumnStretch(col, 0 if stacked else 2)

    @staticmethod
    def _label(text, style, height=None, left=False):
        label = QLabel(text)
        label.setObjectName(style)
        if height is not None:
            label.setFixedHeight(height)
        label.setAlignment(Qt.AlignVCenter | Qt.AlignLeft if left else Qt.AlignCenter)
        return label

    @staticmethod
    def _row(parent, ncols, header=False, *, paired_steps=True):
        band = QFrame()
        band.setObjectName("estimateHead" if header else "estimateRow")
        line = QGridLayout(band)
        if paired_steps:
            line.setContentsMargins(6, 1 if header else 0, 4, 1)
            line.setHorizontalSpacing(2)
        else:
            line.setContentsMargins(10, 2, 8, 2 if header else 5)
            line.setHorizontalSpacing(3)
        line.setVerticalSpacing(0)
        line.setColumnMinimumWidth(0, 103)
        line.setColumnMinimumWidth(1, 55)
        stride = 2 if paired_steps else 1
        for i in range(2, 2 + ncols * stride, stride):
            line.setColumnMinimumWidth(i, 89 if paired_steps else 130)
            line.setColumnStretch(i, 3)
            if paired_steps:
                line.setColumnMinimumWidth(i + 1, 58)
                line.setColumnStretch(i + 1, 2)
        parent.addWidget(band)
        return line

    def clear_truth(self):
        for cell in self.truth_labels.values():
            cell.clear()
            cell.setToolTip("")
        self.truth_labels.clear()

    def build(self, design, truth, fields):
        self.rows.clear()
        self.truth_labels.clear()
        self._groups.clear()
        body = QWidget()
        groups = QVBoxLayout(body)
        groups.setContentsMargins(0, 0, 0, 0)
        groups.setSpacing(0)
        groups.setSizeConstraint(QLayout.SetMinimumSize)
        nominal, hidden = design["nominal"], design["hidden"]
        for kind, title in self.TITLES.items():
            names = [n for n, ref in nominal.items() if n in hidden and ref["kind"] == kind]
            if not names:
                continue
            keys = [k for k in PARAMETERS if any(k in hidden[n] for n in names)]
            header = self._row(groups, len(keys), True)
            heads = [text for k in keys for text in (self.HEADERS[k], "Step")]
            captions, rows = [], []
            self._groups.append((header, captions, rows))
            for col, text in enumerate([title, "Value", *heads]):
                caption = self._label(text, "columnTitle", left=col < 2)
                header.addWidget(caption, 0, col)
                if text == "Step":
                    captions.append(caption)
            for name in names:
                line = self._row(groups, len(keys))
                self.rows[name] = line
                optic = self._label(NAMES[name], "opticName", left=True)
                optic.setToolTip(name)
                line.addWidget(optic, 1, 0)
                line.addWidget(self._label("Nominal", "muted", left=True), 0, 1)
                line.addWidget(self._label("Estimate", "estimateName", left=True), 1, 1)
                step_label = self._label("Step", "stepHint", left=True)
                step_label.hide()
                line.addWidget(step_label, 2, 1)
                steps = []
                rows.append((line, step_label, steps))
                if truth:
                    line.addWidget(self._label("Truth", "truth", left=True), 3, 1)
                for index, key in enumerate(keys):
                    col = 2 + 2 * index
                    if key not in hidden[name]:
                        continue
                    ref = nominal[name]
                    baseline = f"{ref[key]:.8g}" if key in ref else "—"
                    hint = physical_hint(design["info"]["level"], name, key, ref, True)
                    nominal_cell = self._label(baseline, "muted")
                    nominal_cell.setToolTip(hint)
                    line.addWidget(nominal_cell, 0, col)
                    field = parameter_box(name, key, ref)
                    field.setToolTip(hint)
                    fields[name, key] = field
                    line.addWidget(field, 1, col)
                    step = StepSize(field, field.accessibleName())
                    # Let the grid set the row height, respecting the stylesheet
                    # minimum instead of the platform's padded spin box size hint.
                    for editor in (field, step):
                        editor.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
                    line.addWidget(step, 1, col + 1)
                    steps.append((col, step))
                    if truth:
                        value = truth.get((name, key))
                        cell = self._label("—" if value is None else f"{value:.8g}", "truth")
                        cell.setToolTip(hint if value is None else f"{hint}\nPractice truth   {value!r}")
                        self.truth_labels[name, key] = cell
                        line.addWidget(cell, 3, col)
        groups.addStretch(1)
        self._fit_groups()
        self.setWidget(body)
        self.verticalScrollBar().setValue(0)
        self.horizontalScrollBar().setValue(0)


class Controls(QFrame):
    edited = Signal()
    estimates_edited = Signal(object)
    reset_requested = Signal()

    def __init__(self, free=False):
        super().__init__()
        self.free = free
        self.level = DEFAULT_LEVEL
        self.setObjectName("card")
        self.lens_inputs = {}
        self.coil_inputs = {}
        self.parameters = {}
        self._prior_steps = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.setSpacing(0)
        top = self.top = QHBoxLayout()
        top.setContentsMargins(12, 10, 12, 6)
        top.setSpacing(4 if free else 8)
        top.addWidget(QLabel("Specimen"))
        self.specimen = Choice(wheel=True)
        self.specimen.addItems(["In", "Out"])
        self.specimen.setToolTip("Specimen   ·   In or Out")
        self.specimen.setMinimumWidth(62)
        self.specimen.currentIndexChanged.connect(self.edited)
        top.addWidget(self.specimen)
        top.addSpacing(3)
        top.addWidget(QLabel("HT (V)" if free else "HT offset (V)"))
        self.ht = Number(-20, 20, 0.1, 4, 0)
        self.ht.setToolTip(f"High-tension offset\nCommand range   {self.ht.minimum():g} to {self.ht.maximum():g} V")
        self.ht.setFixedWidth(78 if free else 98)
        self.ht.valueChanged.connect(self.edited)
        top.addWidget(self.ht)
        top.addWidget(StepSize(self.ht, "HT offset (V)", inline=True))
        if free:
            self.noise_label = QLabel("Noise seed")
            self.noise_label.setToolTip("Noise seed")
            top.addWidget(self.noise_label)
            self.noise = QSpinBox()
            self.noise.setRange(-1, 2_147_483_647)
            self.noise.setSpecialValueText("Auto")
            self.noise.setValue(-1)
            self.noise.setFixedWidth(95)
            self.noise.setToolTip("Noise seed   ·   Auto or 0 to 2147483647\nAuto uses fresh noise.")
            self.noise.valueChanged.connect(self.edited)
            top.addWidget(self.noise)
            top.addWidget(StepSize(self.noise, "Noise seed", inline=True))
        top.addStretch()
        self.reset = QPushButton("Reset" if free else "Reset controls")
        self.reset.setMinimumWidth(62 if free else 112)
        self.reset.clicked.connect(self.reset_requested)
        top.addWidget(self.reset)
        layout.addLayout(top)
        self.lens_bar = QWidget()
        row = QHBoxLayout(self.lens_bar)
        row.setContentsMargins(12, 0, 12, 6)
        row.setSpacing(8)
        if free:
            self.approach = QLabel()
            self.approach_state = QLabel()
            self.approach_state.setObjectName("muted")
            row.addWidget(self.approach)
            row.addStretch()
            row.addWidget(self.approach_state)
        else:
            row.addWidget(QLabel("Lens normalisation"))
            self.normalisation = Choice()
            self.normalisation.setAccessibleName("Lens normalisation")
            self.normalisation.addItem("0 → Target", 1)
            self.normalisation.addItem("2 → Target", -1)
            self.normalisation.addItem("Off (history)", 0)
            self.normalisation.setToolTip(
                "Set the approach for manual images, Reset and scans. Free Control follows.\n"
                "Changing this choice takes no challenge image. Load and Restore seed always start from zero.\n"
                "Find & match prepares each image from its planned direction.")
            row.addWidget(self.normalisation)
            row.addStretch()
            caption = QLabel("No exposure")
            caption.setObjectName("muted")
            row.addWidget(caption)
            self.normalise = QPushButton("Normalise now")
            self.normalise.setToolTip(
                "Move the lenses to the selected endpoint and back to the staged excitations.\n"
                "Leave the displayed image and acquisition counter unchanged.")
            row.addWidget(self.normalise)
        layout.addWidget(self.lens_bar)
        self.lens_bar.hide()
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        if free:
            steps = {2: 49, 3: 54, 4: 60, 5: 66}
            self.lenses = ParameterTable(
                ["Lens", "Excitation", "z (mm)", "Half-width", "Gain (×)", "Hyst."],
                [83, 71, 69, 64, 69], steps, compact=True)
            self.lenses.horizontalHeaderItem(1).setToolTip("Live excitation from the left pane")
            self.lenses.horizontalHeaderItem(4).setToolTip("Glaser field half-width in mm")
            self.lenses.horizontalHeaderItem(8).setToolTip("Hysteresis fraction")
            self.deflectors = ParameterTable(
                ["Deflector", "X (units)", "Y (units)", "z (mm)", "mT/unit", "Angle (°)"],
                [65, 65, 75, 66, 65], {1: 50, 2: 50, 3: 50, 4: 60, 5: 50}, compact=True)
        else:
            self.lenses = ParameterTable(
                ["Lens", "Excitation", "z (mm)", "Half-width (mm)", "Gain", "B₀ (T)"],
                [103, 76, 110, 56, 90], {1: 75})
            self.deflectors = ParameterTable(
                ["Deflector", "X (units)", "Y (units)", "z (mm)", "mT/unit", "Angle (°)"],
                [91, 91, 72, 72, 73], {1: 63, 2: 63})
        self.apertures = ParameterTable(["Aperture", "z (mm)", "Design Ø (µm)", "State"],
                                        [120, 140, 90], {1: 68} if free else {})
        self.tabs.addTab(self.lenses, "Lenses")
        self.tabs.addTab(self.deflectors, "Deflectors")
        self.tabs.addTab(self.apertures, "Apertures")
        if not free:
            self.tabs.addTab(self._estimate_page(), "Estimates")
            self.tabs.setCurrentIndex(3)
        self.uncertainty = UncertaintyView(self)
        self.notes = QLabel()
        self.notes.setObjectName("notes")
        self.notes.setWordWrap(True)
        layout.addWidget(self.notes)
        self.tabs.currentChanged.connect(self._note)
        self._note(self.tabs.currentIndex())

    def set_compact(self, compact):
        self.top.setContentsMargins(*((6, 4, 6, 3) if compact else (12, 10, 12, 6)))
        self.top.setSpacing(4 if compact or self.free else 8)
        self.lens_bar.layout().setContentsMargins(*((6, 0, 6, 3) if compact else (12, 0, 12, 6)))
        if self.free:
            self.noise_label.setText("Noise" if compact else "Noise seed")
        else:
            self.estimate_tools.setContentsMargins(*((6, 3, 6, 3) if compact else (12, 5, 12, 5)))
        self.notes.setVisible(not compact)

    def _note(self, index):
        if self.free:
            notes = [
                "Excitation follows the left pane. Half-width in mm. Hysteresis 0.002 = 0.2%.",
                "X and Y −10 to +10   ·   Gain in mT per unit   ·   Rotation in degrees.",
                "C2 position is adjustable. Diameter and insertion states are fixed by the model.",
            ]
        else:
            notes = [
                "Excitation 0–2   ·   Other values are nominal. B₀ is the peak field at 1.0.",
                "X and Y −10 to +10   ·   Position, gain and rotation are nominal values.",
                "C2 stays in. The objective and selected area apertures stay out.",
                "Auto simulate sends estimate edits to Free Control only. The challenge counter stays unchanged.",
            ]
            if self.level == "L3":
                notes[3] = "Hysteresis has no published nominal value. Initial estimate 0. Fraction 0.002 = 0.2%."
        text = notes[index]
        if self.free and hasattr(self, "target_level"):
            text = f"Blue fields are {self.target_level} targets.   " + text
        self.notes.setText(text)
        self.tabs.setTabToolTip(index, text)

    def _estimate_page(self):
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        tools = self.estimate_tools = QHBoxLayout()
        tools.setContentsMargins(12, 5, 12, 5)
        tools.setSpacing(8)
        self.truth_status = QLabel()
        self.truth_status.setObjectName("muted")
        tools.addWidget(self.truth_status)
        tools.addStretch()
        self.import_button = QPushButton("From Free Control")
        self.import_button.setToolTip("Copy the right-hand physical inputs into unlocked estimates only.")
        tools.addWidget(self.import_button)
        reset = QPushButton("Use nominal values")
        reset.setToolTip("Restore nominal values for unlocked estimates only.")
        reset.clicked.connect(self.reset_estimates)
        tools.addWidget(reset)
        box.addLayout(tools)
        self.params = EstimateGrid()
        box.addWidget(self.params)
        return page

    def clear_truth(self):
        self.params.clear_truth()
        self.truth_status.clear()

    def _estimates(self, design, truth):
        seed = design["info"]["seed"]
        values = {}
        if is_practice(seed) and truth:
            for name, keys in design["hidden"].items():
                for key in keys:
                    try:
                        values[name, key] = float(truth[name][key])
                    except (KeyError, TypeError, ValueError):
                        continue
        self.params.build(design, values, self.parameters)
        for axis, field in self.parameters.items():
            field.valueChanged.connect(lambda value, key=axis: self.estimates_edited.emit(key))
        if values:
            self.truth_status.setText(f"Practice seed {seed}   ·   Read-only truth")
            self.tabs.setCurrentIndex(3)
        else:
            mode = "Practice" if is_practice(seed) else "Blind"
            self.truth_status.setText(f"{mode} seed {seed}   ·   Truth unavailable")
        self.tabs.setTabText(3, f"{self.level} estimates ({len(self.parameters)})")

    def _physical(self, name, key):
        field = parameter_box(name, key, self.design["nominal"][name])
        field.setButtonSymbols(QDoubleSpinBox.NoButtons)
        field.valueChanged.connect(self.edited)
        self.parameters[name, key] = field
        return field

    def uncertainty_reference(self, axis):
        name, key = axis
        label, unit = PARAMETERS[key][:2]
        prior = _prior_scale()(key, self.design["nominal"][name])
        return f"{NAMES[name]}   ·   {label}", unit, prior

    def _reference(self, name, key, text):
        ref = self.design["nominal"][name]
        hidden = key in self.design["hidden"].get(name, ())
        return reference_item(text, physical_hint(self.level, name, key, ref, hidden))

    def populate(self, design, truth=None):
        self.uncertainty.clear()
        self._prior_steps.update(self.step_sizes())
        self.design = design
        self.level = design["info"]["level"]
        if self.free:
            self.reset.setToolTip("Keep linked lenses and physical parameters. Reset other controls and simulate.")
        else:
            self.lens_bar.setVisible(self.level == "L3")
            self.reset.setToolTip("Reset controls and take one frame using the selected lens approach."
                                  if self.level == "L3" else "Return commands to nominal and take one frame.")
        for table in (self.lenses, self.deflectors, self.apertures):
            table.setRowCount(0)
        self.lens_inputs.clear()
        self.coil_inputs.clear()
        self.parameters.clear()
        elements = {e["name"]: e for e in design["elements"]}
        defaults = design["defaults"]
        for name, ref in design["nominal"].items():
            z = f'{ref["z_mm"]:.2f}'
            kind = ref["kind"]
            if kind == "lens":
                field = Number(*elements[name]["range"], LENS_STEP, 6, defaults.lenses[name])
                field.setToolTip(f"{NAMES[name]}   ·   Relative excitation\n"
                                 f"Command range   {field.minimum():g} to {field.maximum():g}\n"
                                 f"Nominal   {defaults.lenses[name]:g}")
                self.lens_inputs[name] = field
                if self.free:
                    field.setReadOnly(True)
                    field.setProperty("linked", True)
                    field.setButtonSymbols(QDoubleSpinBox.NoButtons)
                    field.setAlignment(Qt.AlignCenter)
                    field.setToolTip(field.toolTip() + "\nLinked to the left pane. Edit excitation there.")
                    fields = [self._physical(name, k) for k in ("z_mm", "half_width_mm", "gain", "hysteresis")]
                    self.lenses.row(name, field, *fields)
                else:
                    field.valueChanged.connect(self.edited)
                    b0 = ref["peak_field_T_at_1"]
                    self.lenses.row(name, field, self._reference(name, "z_mm", z),
                                    self._reference(name, "half_width_mm", f'{ref["half_width_mm"]:.3f}'),
                                    self._reference(name, "gain", f'{ref["gain"]:.2f}'),
                                    reference_item(f"{b0:.6f}", f"{NAMES[name]}   ·   Nominal B₀\n"
                                                   f"Fixed reference   {b0:.10g} T at unit gain and excitation."))
            elif kind == "deflector":
                pair = [Number(*elements[name]["range"], COIL_STEP, 5, value) for value in defaults.deflectors[name]]
                for axis, field in zip("XY", pair):
                    field.setToolTip(f"{NAMES[name]}   ·   {axis} deflection\n"
                                     f"Command range   {field.minimum():g} to {field.maximum():g} units")
                    field.valueChanged.connect(self.edited)
                self.coil_inputs[name] = pair
                if self.free:
                    fields = [self._physical(name, k) for k in ("z_mm", "gain_mT_per_unit", "rotation_deg")]
                    self.deflectors.row(name, *pair, *fields)
                else:
                    self.deflectors.row(name, *pair, self._reference(name, "z_mm", z),
                                        self._reference(name, "gain_mT_per_unit", f'{ref["gain_mT_per_unit"]:.3f}'),
                                        self._reference(name, "rotation_deg", f'{ref["rotation_deg"]:.2f}'))
            elif kind == "aperture":
                if self.free and name == "c2_aperture":
                    z = self._physical(name, "z_mm")
                elif self.free:
                    z = reference_item(z, f"{NAMES.get(name, name)} aperture   ·   Fixed position   {z} mm")
                else:
                    z = self._reference(name, "z_mm", z)
                diameter = f'{ref["diameter_um"]:g}'
                state = "In" if name == "c2_aperture" else "Out"
                self.apertures.row(name, z, reference_item(diameter, f"Fixed aperture diameter   {diameter} µm"),
                                   reference_item(state, f"Fixed aperture state   {state}"))
        if not self.free:
            self._estimates(design, truth)
        for field in self.parameters.values():
            field.valueChanged.connect(self.uncertainty.clear)
        requested = {(name, key) for name, keys in design["hidden"].items() for key in keys}
        missing = requested.difference(self.parameters)
        if missing:
            raise ValueError(f"Unsupported {self.level} parameters: {sorted(missing)}")
        if self.free:
            self.mark_targets(self.level, requested)
        self.set_steps(self._prior_steps)
        self._note(self.tabs.currentIndex())
        self.set_commands(defaults)

    def step_fields(self):
        fields = {".".join(axis): field for axis, field in
                  (self.control_fields() | self.parameters).items()
                  if not (self.free and axis[1] == "excitation")}
        if self.free:
            fields["camera.noise_seed"] = self.noise
        return fields

    def step_sizes(self, include_inactive=False):
        current = {key: field.singleStep() for key, field in self.step_fields().items()}
        return self._prior_steps | current if include_inactive else current

    def set_steps(self, steps):
        for key, field in self.step_fields().items():
            if key in steps:
                field.step_box.setValue(steps[key])

    def parameter_values(self):
        return {key: field.input_value() for key, field in self.parameters.items()}

    def control_fields(self):
        fields = {(name, "excitation"): box for name, box in self.lens_inputs.items()}
        for name, (x, y) in self.coil_inputs.items():
            fields[name, "x"] = x
            fields[name, "y"] = y
        fields[HT] = self.ht
        return fields

    def set_scan_locks(self, plan):
        for fields, axes in ((self.control_fields(), plan.control_steps if plan else {}),
                             (self.parameters, plan.model_steps if plan else {})):
            for axis, box in fields.items():
                box.setReadOnly(plan is not None and axis not in axes)
                box.step_box.setEnabled(not box.isReadOnly())
                box.setProperty("fixed", box.isReadOnly())
                box.style().unpolish(box)
                box.style().polish(box)
        # A full command reset would overwrite fixed controls.
        self.reset.setEnabled(plan is None or len(plan.control_steps) == len(self.control_fields()))

    def mark_targets(self, level, targets):
        for pair, field in self.parameters.items():
            name, key = pair
            ref = self.design["nominal"][name]
            field.setToolTip(physical_hint(level, name, key, ref, pair in targets))
            field.setProperty("target", pair in targets)
            field.style().unpolish(field)
            field.style().polish(field)
        self.target_level = level
        self._note(self.tabs.currentIndex())

    def set_parameters(self, values):
        for pair, field in self.parameters.items():
            if field.isReadOnly():
                continue
            name, key = pair
            field.set_input_value(values.get(pair, initial_estimate(self.design["nominal"][name], key)))

    def reset_estimates(self):
        self.set_parameters({})

    def show_lens_link(self, level, lenses, directions, matches):
        """Explain the linked inputs, including a preview staged ahead of the photo."""
        self.lens_bar.setVisible(level == "L3")
        if level != "L3":
            return
        states = {n: "Off" if v == 0 else "Rising" if directions[n] > 0 else "Falling"
                  for n, v in lenses.items()}
        counts = Counter(states.values())
        self.approach.setText("Linked lenses     " + "   /   ".join(
            f"{label} {counts[label]}" for label in ("Rising", "Falling", "Off")))
        self.approach_state.setText("Same as left photo" if matches else "Different from left photo")
        self.lens_bar.setToolTip("\n".join(f"{NAMES[n]}   {v:g}   {states[n]}" for n, v in lenses.items()))

    def set_lenses(self, lenses):
        for name, field in self.lens_inputs.items():
            field.set_input_value(lenses[name])

    def set_commands(self, commands):
        self.specimen.setCurrentIndex(0 if commands.specimen else 1)
        self.ht.set_input_value(commands.ht_volts)
        self.set_lenses(commands.lenses)
        for name, pair in self.coil_inputs.items():
            for field, value in zip(pair, commands.deflectors[name]):
                field.set_input_value(value)

    def commands(self, exposure_ms, binning):
        return Commands(
            {k: field.input_value() for k, field in self.lens_inputs.items()},
            {k: (x.input_value(), y.input_value()) for k, (x, y) in self.coil_inputs.items()},
            self.specimen.currentIndex() == 0, self.ht.input_value(), exposure_ms, binning,
        )
