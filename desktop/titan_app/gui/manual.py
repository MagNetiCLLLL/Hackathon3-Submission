"""Manual controls and write-through recording for the two independent columns."""

from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

from PySide6.QtCore import QSettings, QSignalBlocker, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QFrame, QHBoxLayout, QInputDialog, QLabel, QMessageBox,
    QPushButton, QSizePolicy,
)

from titan_app.gui.controls import Choice, design_steps
from titan_app.environment import HERE
from titan_app.titan import lens_directions
from titan_app.workflows.manual_store import ManualStore


@dataclass
class Capture:
    result: object
    context: dict
    record: dict | None
    error: str = ""


def capture(store, context, source, function, args):
    """Run on the single column worker. A failed write must not repeat a charged shot."""
    free = context["source"] == "free"
    result = function(*args)
    frame = result
    if context["operation"] == "load":
        design, frame, truth = result
        nominal = design["nominal"]
        context["nominal"] = nominal
        context["estimates"] = {(n, k): nominal[n].get(k, 0.0)
                                for n, keys in design["hidden"].items() for k in keys}
        if truth:
            context["truth"] = {(n, k): v for n, fields in truth.items() for k, v in fields.items()}
    elif context["operation"] == "start":
        design, frame = result
        context["nominal"] = design["nominal"]
    if context["operation"] in ("start", "load"):
        context["step_sizes"] = design_steps(design, context["step_sizes"], linked_lenses=free)
    if free:
        context.update(source.snapshot())
        if context.get("noise_seed") is None:
            # The public local NominalModel has seed zero and samples before incrementing.
            context["sampling_seed"] = frame.count - 1
        else:
            context["sampling_seed"] = context["noise_seed"]
        # The display also counts solver renders produced by independent
        # local columns. They do not advance this model's noise generator.
        if "display_count" in context:
            result = frame = replace(frame, count=context.pop("display_count"))
    else:
        # Store the current hysteresis branch without duplicating a growing session history.
        context["lens_directions"] = lens_directions(frame.commands.lenses, source.lens_history)
    return save_capture(store, context, result, frame)


def save_capture(store, context, result, frame):
    """Record a completed shot without issuing a new camera request."""
    try:
        return Capture(result, context, store.save(frame, context))
    except Exception as exc:
        return Capture(result, context, None, str(exc) or repr(exc))


class ManualTools:
    """Keep timer state and recording metadata independent for each pane."""

    def __init__(self, window, save_dir=None):
        self.w = window
        self.settings = QSettings(str(HERE / "runs" / "manual.ini"), QSettings.IniFormat)
        self.persist = save_dir is None
        self.store = ManualStore(save_dir or self.settings.value("folder", str(HERE / "runs" / "manual")))
        self.retry = []
        self.saved = 0
        self.recalled = None
        self.truth = None
        self.session_id = None
        left, right = window.left, window.right
        for panel in (left, right):
            panel.auto = QCheckBox("Auto acquire" if panel is left else "Auto simulate")
            panel.auto.setChecked(True)
            panel.auto.setToolTip("After 350 ms without another edit, take one challenge exposure."
                                  if panel is left else "Simulate after 350 ms without another edit. No challenge cost.")
            panel.timer = QTimer(window)
            panel.timer.setSingleShot(True)
            panel.timer.timeout.connect(lambda p=panel: self.fire(p))
            panel.auto.toggled.connect(lambda on, p=panel: self.toggle(p, on))
            panel.changed = False
            panel.record = panel.record_root = None
            bar = QFrame()
            bar.setObjectName("manualBar")
            panel.layout().insertWidget(1, bar)
            panel.tools = QHBoxLayout(bar)
            panel.tools.setContentsMargins(12, 6, 12, 6)
            panel.tools.setSpacing(7)
            panel.tools.addWidget(panel.auto)

        left.tools.addSpacing(5)
        hint = QLabel("Δ  Step size per field")
        hint.setObjectName("stepHint")
        hint.setToolTip("Each Step or Δ box controls its own value on the left. "
                        "Scroll on a step to multiply or divide it by ten.")
        left.tools.addWidget(hint)
        self.choose = QPushButton("Save folder…")
        self.choose.setToolTip("Choose the shared output folder for both manual cameras.")
        self.choose.clicked.connect(self.choose_folder)
        left.tools.addWidget(self.choose)
        self.path = QPushButton()
        self.path.setObjectName("archivePath")
        self.path.setMinimumWidth(80)
        self.path.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.path.clicked.connect(self.open_folder)
        left.tools.addWidget(self.path, 1)

        self.pin = QPushButton("Save point")
        self.pin.clicked.connect(self.save_point)
        self.pin.setToolTip("Name the displayed Free Control image and its applied settings.")
        right.tools.addWidget(self.pin)
        self.points = Choice()
        self.points.setSizeAdjustPolicy(Choice.AdjustToMinimumContentsLengthWithIcon)
        self.points.setMinimumContentsLength(10)
        self.points.setPlaceholderText("Saved points")
        self.points.currentIndexChanged.connect(self._point_selected)
        right.tools.addWidget(self.points, 1)
        self.recall = QPushButton("Recall")
        self.recall.clicked.connect(self.recall_point)
        self.recall.setToolTip("Recall saved settings except linked lenses. Auto simulate refreshes mismatched images.")
        right.tools.addWidget(self.recall)
        self.compare = QPushButton("Compare")
        self.compare.setToolTip("Select two images from the current cameras and saved points.")
        self.compare.clicked.connect(self.compare_points)
        right.tools.addWidget(self.compare)
        self.reload_points()
        self._path_label()

    def _path_label(self):
        root = self.store.root
        title = root.name or str(root)
        if len(title) > 16:
            title = title[:7] + "…" + title[-7:]
        self.path.setText(f"{title}  ·  {self.saved} saved" if not self.retry
                          else f"{len(self.retry)} unsaved")
        self.path.setToolTip(f"{root}\nOpen folder · Raw NPZ, PNG previews and frames.jsonl")

    def open_folder(self):
        try:
            self.store.root.mkdir(parents=True, exist_ok=True)
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.store.root))):
                raise OSError("Could not open the selected folder.")
        except OSError as exc:
            QMessageBox.warning(self.w, "Open folder", str(exc))

    def choose_folder(self):
        path = QFileDialog.getExistingDirectory(self.w, "Choose manual image folder", str(self.store.root))
        if path:
            self.set_folder(Path(path))

    def set_folder(self, path):
        try:
            path = Path(path)
            path.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path):
                pass
            store = ManualStore(path)
            store.slots()
            self.store = store
            self.saved = 0
            if self.persist:
                self.settings.setValue("folder", str(path))
                self.settings.sync()
            self.reload_points()
            while self.retry:
                panel, frame, context = self.retry[0]
                record = store.save(frame, context)
                if panel.frame is frame:
                    panel.record, panel.record_root = record, path
                self.saved += 1
                self.retry.pop(0)
        except Exception as exc:
            QMessageBox.warning(self.w, "Cannot save in this folder", str(exc))
        finally:
            self._path_label()
            self.enable()

    def context(self, free, operation):
        w = self.w
        loading = operation == "load" or (w.busy and w.operation == "load")
        level, seed = ((w.level.currentText(), w.seed.value()) if loading or not w.connected
                       else (w.frame.level, w.frame.seed))
        panel = w.right if free else w.left
        steps = panel.step_sizes(include_inactive=operation in ("load", "start"))
        if not free:
            steps["session.seed"] = w.seed.singleStep()
        payload = dict(source="free" if free else "challenge", level=level, seed=seed,
                       session_id=self.session_id, step_sizes=steps, operation=operation)
        if free:
            payload["noise_seed"] = w._free_inputs()[2] if operation == "simulate" else None
            if operation != "start":
                payload["nominal"] = w.right.controls.design["nominal"]
        elif operation != "load":
            payload.update(nominal=w.controls.design["nominal"], estimates=w.controls.parameter_values())
            if self.truth:
                payload["truth"] = self.truth
        if not free and level == "L3" and operation in ("load", "reset", "acquire"):
            payload["normalisation"] = 1 if operation == "load" else w.lens_branch()
        return payload

    def recorded(self, panel, item, frame):
        panel.record = item.record
        panel.record_root = self.store.root
        if item.context["operation"] == "load":
            self.truth = item.context.get("truth")
        if item.error:
            self.retry.append((panel, frame, item.context))
            self.w.left.auto.setChecked(False)
            self.w.right.auto.setChecked(False)
            QMessageBox.warning(self.w, "Frame not saved", f"{item.error}\n\nAuto updates paused. "
                                "Select a writable Save folder to retry without a new exposure.")
        else:
            self.saved += 1
        self._path_label()

    def edited(self, panel):
        if self.w.closing:
            return
        panel.changed = True
        if panel.auto.isChecked():
            panel.timer.start(350)
        if panel is self.w.left:
            self.w.normalised_link = None
            self.w._update_status()
        else:
            self.w._update_free_status()
            self.enable()

    def toggle(self, panel, checked):
        if checked:
            self.edited(panel)
        else:
            panel.timer.stop()
            if panel is self.w.left:
                self.w._update_status()
            else:
                self.w._update_free_status()

    def fire(self, panel):
        w = self.w
        if w.closing or w.stopped or w.solver.running or not panel.auto.isChecked() or panel.frame is None:
            return
        if panel is w.left:
            if not w._selection_loaded():
                return
            if w.busy:
                if w.operation == "acquire":
                    panel.timer.start(100)
            elif w.session.counter and w.session.counter.can_acquire and w._commands() != w.frame.commands:
                w.acquire()
        elif w.busy and w.operation in ("reset", "scan", "load", "normalise"):
            # Wait for the applied lens values and approach directions.
            panel.timer.start(100)
        elif w.free_busy:
            if w.free_action == "simulate":
                panel.timer.start(100)
        elif w._free_inputs() != w.applied_free:
            w.simulate()

    def enable(self):
        w = self.w
        idle = not (w.busy or w.free_busy or w.closing)
        self.choose.setEnabled(idle)
        ready = idle and w.right.frame is not None
        self.pin.setEnabled(ready and w.right.record is not None and w._free_inputs() == w.applied_free)
        has_point = self.points.currentIndex() >= 0
        self.compare.setEnabled(idle and ((has_point and self.points.count() > 1) or
                                         (ready and (has_point or w.connected) and w.right.record is not None)))
        self.recall.setEnabled(ready and has_point)
        self.points.setEnabled(idle and self.points.count() > 0)

    def reload_points(self):
        self.points.clear()
        try:
            self.point_steps = []
            for entry in self.store.slot_entries():
                self.point_steps.append(entry.get("step_sizes"))
                self.points.addItem(entry["label"], entry["id"])
            self.points.setCurrentIndex(self.points.count() - 1)
        except Exception as exc:
            QMessageBox.warning(self.w, "Cannot list saved points", str(exc))

    def _point_selected(self):
        self.points.setToolTip(self.points.currentText())
        self.enable()

    def save_point(self):
        panel = self.w.right
        record = panel.record
        if not record or self.w._free_inputs() != self.w.applied_free:
            return
        default = f"{record['level']} · Seed {record['seed']} · Point {self.points.count() + 1}"
        name, accepted = QInputDialog.getText(self.w, "Save Free Control point", "Point name", text=default)
        if not accepted:
            return
        try:
            if panel.record_root != self.store.root:
                record = self.store.save(panel.frame, record["context"])
                panel.record, panel.record_root = record, self.store.root
                self.saved += 1
                self._path_label()
            self.store.pin(record, name.strip() or default, step_sizes=panel.step_sizes())
            self.reload_points()
            self.enable()
        except Exception as exc:
            QMessageBox.warning(self.w, "Cannot save point", str(exc))

    def recall_point(self):
        w, panel = self.w, self.w.right
        try:
            frame, record = self.store.read(self.points.currentData())
            data = record["context"]
            physical = {tuple(k.split(".")): v for k, v in data["physical"].items()}
            if record["source"] != "free" or physical.keys() != panel.controls.parameters.keys():
                raise ValueError("This point does not contain the full Free Control design.")
            panel.timer.stop()
            with QSignalBlocker(panel.controls), QSignalBlocker(panel.camera):
                panel.controls.set_parameters(physical)
                panel.set_commands(w.linked_commands(frame.commands))
                noise = data.get("noise_seed")
                panel.controls.noise.setValue(-1 if noise is None else noise)
                steps = self.point_steps[self.points.currentIndex()] or data.get("step_sizes")
                if steps is None and "step_size" in data:
                    # Snapshots created before field-specific steps used a single decimal increment.
                    steps = {k: data["step_size"] for k in panel.step_sizes() if k != "camera.noise_seed"}
                if steps:
                    panel.set_steps(steps)
            self.recalled = self.points.currentText()
            panel.record, panel.record_root, panel.frame = record, self.store.root, frame
            # Display the archived image with its real provenance until a new one arrives.
            w.applied_free = (frame.commands, panel.controls.parameter_values(), noise, data["lens_directions"])
            panel.camera.display(frame)
            panel.camera.values["Acquisitions"].setText(str(w.free_count))
            panel.camera.seed.setText("Saved point")
            if w._free_inputs() != w.applied_free:
                self.edited(panel)
            else:
                w._update_free_status()
            self.enable()
        except Exception as exc:
            QMessageBox.warning(w, "Cannot recall point", str(exc))

    def compare_points(self):
        from titan_app.gui.manual_compare import CompareDialog
        panel = self.w.right
        try:
            left = self.w.left
            challenge = (left.frame, left.record or {}) if self.w.connected else None
            frame = panel.frame if panel.record else None
            dialog = CompareDialog(self.store, frame, panel.record, self.points.currentData(), self.w,
                                   challenge=challenge)
            dialog.exec()
            dialog.deleteLater()
        except Exception as exc:
            QMessageBox.warning(self.w, "Cannot compare images", str(exc))
