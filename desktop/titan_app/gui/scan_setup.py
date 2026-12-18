"""Edit two independent sets of scan axes for the currently loaded case."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
    QFormLayout, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from titan_app.gui.controls import EstimateGrid, NAMES, Number
from titan_app.workflows.scan import ScanPlan, with_controls
from titan_app.gui.ui_layout import fit_dialog


class TrainingSetup(QDialog):
    """Configure a joint sample of the selected physical axes, not an excitation scan."""

    def __init__(self, parent, plan):
        super().__init__(parent)
        self.setWindowTitle("Training pairs")
        layout = QVBoxLayout(self)
        title = QLabel(f"{plan.level}    /    Sampled: {len(plan.model_steps)}"
                       f"    /    Fixed: {len(plan.parameters) - len(plan.model_steps)}")
        title.setObjectName("heading")
        layout.addWidget(title)
        note = QLabel("Generate paired specimen-in and specimen-out images in the local model. "
                      "Each pair uses one physical column with the staged commands and camera settings. "
                      "Only specimen insertion and noise change within a pair.")
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        layout.addLayout(form)
        self.inputs = {}
        for name, label, low, high, initial in (
            ("pairs", "Sampled pairs", 1, 65536, 256),
            ("seed", "Sampling seed", 0, 2147483647, 42),
            ("workers", "Local workers", 1, 8, 2),
        ):
            field = QSpinBox()
            field.setRange(low, high)
            field.setValue(initial)
            self.inputs[name] = field
            form.addRow(label, field)
        self.inputs["scale"] = Number(0.01, 2.5, 0.1, 2, 1.0)
        form.addRow("Spread in prior standard deviations", self.inputs["scale"])
        notes = ("Scrambled Sobol sampling varies all checked model parameters together. "
                 "Values are centered on the estimates and bounded to the nominal prior ±2.5σ. "
                 "The three-point step settings do not apply.")
        if any(name in plan.commands.deflectors and not any(plan.commands.deflectors[name])
               for name, _ in plan.model_steps):
            notes += " Some selected deflectors have zero drive. Their gain and rotation cannot be inferred here."
        hint = QLabel(notes)
        hint.setWordWrap(True)
        hint.setObjectName("notes")
        layout.addWidget(hint)
        self.cost = QLabel()
        self.cost.setObjectName("status")
        self.cost.setWordWrap(True)
        layout.addWidget(self.cost)
        self.inputs["pairs"].valueChanged.connect(self.update_cost)
        self.update_cost()
        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        start = QPushButton("Generate pairs")
        start.setObjectName("primary")
        start.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(start)
        layout.addLayout(buttons)
        fit_dialog(self, 500, self.sizeHint().height())

    def update_cost(self):
        total = 1 + self.inputs["pairs"].value()
        self.cost.setText(f"Including 1 center pair   ·   {2*total} local images   ·   0 challenge shots")

    def options(self):
        return {name: field.value() for name, field in self.inputs.items()}


class Axes(QScrollArea):
    """Keep the axes of each component together, including independent X and Y."""

    def __init__(self, fields, nominal, steps, refresh):
        super().__init__()
        self.setFrameShape(QFrame.NoFrame)
        self.setWidgetResizable(True)
        self.rows = {}
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        titles = EstimateGrid.TITLES | {"ht": "Voltage"}
        captions = EstimateGrid.HEADERS | {"excitation": "Excitation (0 to 2)",
                                           "x": "X (units)", "y": "Y (units)",
                                           "offset_V": "HT offset (V)"}
        for kind, title in titles.items():
            group = [(n, k) for n, k in fields if nominal.get(n, {}).get("kind", "ht") == kind]
            if not group:
                continue
            keys = list(dict.fromkeys(k for _, k in group))
            header = EstimateGrid._row(layout, len(keys), True, paired_steps=False)
            for col, caption in enumerate([title, "Value", *(captions[k] for k in keys)]):
                header.addWidget(EstimateGrid._label(caption, "columnTitle", 26, col < 2), 0, col)
            for name in dict.fromkeys(n for n, _ in group):
                line = EstimateGrid._row(layout, len(keys), paired_steps=False)
                optic = NAMES.get(name, "High tension")
                line.addWidget(EstimateGrid._label(optic, "opticName", 24, True), 0, 0, 3, 1)
                for row, caption in enumerate(("Mode", "Value", "± step")):
                    line.addWidget(EstimateGrid._label(caption, "muted", 26, True), row, 1)
                for col, key in enumerate(keys, 2):
                    axis = (name, key)
                    if axis not in fields:
                        continue
                    source = fields[axis]
                    box = QCheckBox()
                    box.setChecked(axis in steps)
                    precision, delta = source.decimals(), source.singleStep()
                    value = Number(source.minimum(), source.maximum(), delta, precision, source.value())
                    value.setToolTip(source.toolTip())
                    box.setToolTip(source.toolTip())
                    step = Number(10 ** -precision, source.maximum() - source.minimum(),
                                  delta, precision, steps.get(axis, delta))
                    step.setToolTip(f"Scan increment   ·   {step.minimum():.10g} to {step.maximum():.10g}\n"
                                    + source.toolTip())
                    self.rows[axis] = box, value, step
                    for row, (widget, label) in enumerate(zip((box, value, step), ("Mode", "Value", "Step"))):
                        widget.setAccessibleName(f"{optic} {captions[key]} {label}")
                        line.addWidget(widget, row, col, Qt.AlignCenter if row == 0 else Qt.Alignment())
                    for field in (value, step):
                        field.setAlignment(Qt.AlignCenter)
                        field.valueChanged.connect(refresh)
                    box.toggled.connect(lambda _, a=axis: self.update_axis(a))
                    box.toggled.connect(refresh)
                    self.update_axis(axis)
        layout.addStretch()
        self.setWidget(body)

    def update_axis(self, axis):
        box, _, step = self.rows[axis]
        selected = box.isChecked()
        box.setText("Scan" if selected else "Fixed")
        step.setEnabled(selected)

    def select_all(self, enabled):
        for box, _, _ in self.rows.values():
            box.setChecked(enabled)

    def values(self):
        return {a: v.value() for a, (_, v, _) in self.rows.items()}

    def steps(self):
        return {a: step.value() for a, (box, _, step) in self.rows.items() if box.isChecked()}


class ScanSetup(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.frame, self.commands = window.frame, window._commands()
        self.lens_path = window.controls.normalisation.currentText() if self.frame.level == "L3" else None
        self.counter = window.session.counter
        self.run_kind = None
        self.dataset_options = None
        self.plan = None
        self.setWindowTitle("Scan setup")
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        heading = QHBoxLayout()
        title = QLabel(f"{self.frame.level}  /  Seed {self.frame.seed}     Scan setup")
        title.setObjectName("heading")
        title.setWordWrap(True)
        heading.addWidget(title, 1)
        self.budget = QLabel()
        self.budget.setObjectName("badge")
        heading.addWidget(self.budget)
        self.lenses_only = QPushButton("Lenses only")
        self.lenses_only.clicked.connect(self.select_lenses)
        heading.addWidget(self.lenses_only)
        for label, active in (("Fix all", False), ("Scan all", True)):
            button = QPushButton(label)
            button.clicked.connect(lambda _, flag=active: self.tabs.currentWidget().select_all(flag))
            heading.addWidget(button)
        layout.addLayout(heading)
        self.description = QLabel()
        self.description.setWordWrap(True)
        self.description.setObjectName("muted")
        layout.addWidget(self.description)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        c = window.controls
        self.lens_names = set(c.lens_inputs)
        self.pages = {}
        for kind, fields in (("control", c.control_fields()), ("model", c.parameters)):
            steps = window.scan_plan.steps(kind) if window.scan_plan else {}
            page = Axes(fields, c.design["nominal"], steps, self.refresh)
            self.pages[kind] = page
            self.tabs.addTab(page, "")
        self.tabs.setCurrentIndex(window.scan_tab)
        self.tabs.currentChanged.connect(self.refresh)
        self.summary = QLabel()
        self.summary.setObjectName("status")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        footer = QHBoxLayout()
        release = QPushButton("Release locks")
        release.setEnabled(window.scan_plan is not None)
        release.setToolTip("Clear both scan selections and keep the values in the main window.")
        release.clicked.connect(self.accept)
        footer.addWidget(release)
        self.training = QPushButton("Training pairs…")
        self.training.setToolTip("Sample all checked model parameters together and save paired IN/OUT images.")
        self.training.clicked.connect(self.configure_dataset)
        footer.addWidget(self.training)
        footer.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        footer.addWidget(cancel)
        apply = QPushButton("Apply both")
        apply.setToolTip("Stage both pages without acquiring or simulating any images.")
        apply.clicked.connect(lambda: self.finish(False))
        footer.addWidget(apply)
        self.run = QPushButton()
        self.run.setMinimumWidth(176)
        self.run.setObjectName("primary")
        self.run.clicked.connect(lambda: self.finish(True))
        footer.addWidget(self.run)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        layout.addLayout(footer)
        self.refresh()
        fit_dialog(self, 825, 770)

    def select_lenses(self):
        for (name, _), (check, _, _) in self.pages["model"].rows.items():
            check.setChecked(name in self.lens_names)

    def configure_dataset(self):
        plan = self.snapshot()
        settings = TrainingSetup(self, plan)
        if settings.exec():
            self.plan = plan
            self.dataset_options = settings.options()
            self.accept()
        settings.deleteLater()

    def snapshot(self):
        controls, model = self.pages.values()
        return ScanPlan(self.frame.level, self.frame.seed, with_controls(self.commands, controls.values()),
                        model.values(), controls.steps(), model.steps())

    def refresh(self):
        plan = self.snapshot()
        for i, (key, caption) in enumerate((("control", "Acquisition controls"),
                                            ("model", f"{plan.level} model parameters"))):
            page = self.pages[key]
            n = len(plan.steps(key))
            self.tabs.setTabText(i, f"{caption}    {n} scan  /  {len(page.rows) - n} fixed")
        control = self.tabs.currentIndex() == 0
        self.lenses_only.setVisible(not control)
        self.training.setVisible(not control)
        self.training.setEnabled(bool(plan.model_steps))
        kind = "control" if control else "model"
        count = 3 * len(plan.steps(kind))
        if self.counter is None:
            self.budget.setText("Counter unavailable")
        elif self.counter.limit is None:
            projected = self.counter.used + (count if control else 0)
            self.budget.setText(f"{self.counter.used} used  ·  {projected} after scan")
        else:
            left = self.counter.remaining
            cost = count if control else 0
            after = f"{left - cost} after scan" if cost <= left else f"{cost - left} over budget"
            self.budget.setText(f"{left} left  ·  {after}" if cost else f"{left} acquisitions left")
        self.run.setText(f"Acquire {count} images" if control else f"Simulate {count} images")
        self.description.setText(
            ("Scan the loaded challenge using the staged specimen, exposure and binning. "
             "Model estimates stay local. Each axis costs three acquisitions." if control else
             "Scan only the local model at the acquisition page's center values. "
             "Replay the lens commands and use the left estimates. No challenge images are taken."))
        if self.lens_path:
            self.description.setText(self.description.text() + f" Lens normalisation follows {self.lens_path}.")
        self.run.setEnabled(False)
        if not count:
            self.summary.setText("Check a parameter to scan it. Unchecked values stay fixed at the numbers shown.")
            return
        try:
            if control:
                if self.counter is None:
                    raise ValueError("Challenge count unavailable. Cannot start an acquisition scan.")
                self.counter.require(count)
            for axis, _, value, *_ in plan.points(kind):
                _, field, _ = self.pages[kind].rows[axis]
                if not field.minimum() <= value <= field.maximum():
                    raise ValueError(f"Check the center and step for {axis[0]}.{axis[1]}.")
        except ValueError as exc:
            self.summary.setText(str(exc))
            return
        self.summary.setText("One axis at a time: center − step, center + step, then center. Only this tab runs.")
        self.run.setEnabled(True)

    def finish(self, run):
        self.plan = self.snapshot()
        if run:
            self.run_kind = ("control", "model")[self.tabs.currentIndex()]
        self.accept()
