"""Run a full calibration on the active challenge, independent of manual scan axes."""

from datetime import datetime, timezone
from math import isfinite
import sys
from threading import Event
from time import monotonic
import traceback

from PySide6.QtCore import QEvent, Qt, QTimer, QUrl, Signal, Slot, QSignalBlocker
from PySide6.QtGui import QDesktopServices, QPainter
from PySide6.QtWidgets import (
    QBoxLayout, QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QMessageBox, QProgressBar,
    QPushButton, QSizePolicy, QSpinBox, QVBoxLayout, QWidget,
)

from titan_app.gui.controls import initial_estimate
from titan_app.environment import HERE
from titan_app.free_preview import EstimateSnapshot, PreviewBuffer
from titan_app.resources import CPU_BUDGET, LIMIT
from titan_app.solvers.l3_compact import COMPACT_MINIMUM, FULL_MINIMUM
from titan_app.titan import LEVEL_COUNTS, TitanSession, is_practice


class _LiveValue(QLabel):
    """Show a temporary reading over an editor without touching its exact input."""

    def __init__(self, field, estimate):
        super().__init__(field)
        self.value = ""
        self.setAlignment(Qt.AlignCenter)
        self.setTextFormat(Qt.PlainText)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        colors = "background: #e0ebfc; color: #144d8c" if estimate else "background: #d6f4ec; color: #075f59"
        self.setStyleSheet(f"QLabel {{ {colors}; border: 0; padding: 0; }}")
        self.setGeometry(field.rect())
        field.installEventFilter(self)
        self.show()

    def eventFilter(self, field, event):
        if event.type() == QEvent.Resize:
            self.setGeometry(field.rect())
            self.display(self.value)
        return False

    def display(self, value):
        self.value = value
        if isinstance(value, str):
            self.setText(value)
            return
        for digits in range(9, 2, -1):
            text = f"{value:.{digits}g}"
            if self.fontMetrics().horizontalAdvance(text) <= self.width() - 2:
                break
        self.setText(text)


def _run_solver(session, folder, progress, stop, limit, rounds, profile, match_view,
                fixed_schedule, auto_exposure, compare_all, method="baseline", *, on_preview):
    """Import the fitting backend only on the column worker."""
    from titan_app.solvers.solver_api import Solution, run_solver

    options = {}
    if fixed_schedule is not None:
        options["fixed_schedule"] = fixed_schedule
    elif profile == "Standalone":
        options["l3_standalone"] = True
        rounds, method, auto_exposure = 0, "baseline", False
    if profile == "Adaptive":
        options["l3_adaptive"] = True
    if auto_exposure:
        options["auto_exposure"] = True
    if compare_all:
        options["l3_compare_all"] = True
    if method != "baseline":
        options["method"] = method
    # Only the paired practice worker replays a recorded C2 acquisition block.
    options.update(progress=progress, stop=stop, l3_limit=limit, l3_rounds=rounds,
                   l3_compact=profile in ("Compact", "Adaptive"), l3_refine_c2=fixed_schedule is not None,
                   match_view=match_view, on_preview=on_preview)
    if not isinstance(session, TitanSession) or session.column is None:
        # Offline adapters have no live session clock or public budget counter.
        return run_solver(session, folder, **options)

    from titan_app.solvers.run_limits import Guard

    guard = None
    try:
        with Guard(session, folder, stop, team="Titan calibration") as guard:
            if guard.stopped:
                result = Solution(folder, stopped=True)
            else:
                result = run_solver(session, folder, checkpoint=guard.save_fit, **options)
    except InterruptedError as exc:
        result = Solution(folder, frame=getattr(exc, "frame", None), stopped=True, scan_note=str(exc))
    except Exception as exc:
        exc.checkpoint_stage = getattr(guard, "stage", None)
        raise
    # Manually stopping only the optional comparison preserves a finished fit.
    # A guard deadline skips all further GUI work, including report rendering.
    if guard is not None and guard.stopped and guard.reason:
        result.stopped = True
        result.scan_note = guard.reason
    result.checkpoint_stage = getattr(guard, "stage", None)
    return result


def _estimates(submission, window):
    """Validate a complete session-matched solution before touching either editor."""
    frame = window.frame
    if (submission["level"], submission["seed"]) != (frame.level, frame.seed):
        raise ValueError("The solution belongs to a different challenge.")
    if submission["acquisitions"] != window.session.counter.used:
        raise ValueError("The solution and the challenge counter disagree.")
    values = {(n, k): pair for n, fields in submission["estimates"].items() for k, pair in fields.items()}
    if values.keys() != window.controls.parameters.keys():
        raise ValueError(f"Incomplete physical solution for {frame.level}.")
    result = {}
    for axis, (value, sigma) in values.items():
        field = window.controls.parameters[axis]
        if not field.minimum() <= value <= field.maximum() or not isfinite(sigma) or sigma <= 0:
            raise ValueError(f"Invalid solution for {'.'.join(axis)}.")
        result[axis] = value
    return result


def _practice_reference(window, axes):
    """Snapshot the complete read-only practice table only after the fit is final."""
    if not is_practice(window.frame.seed):
        return None
    truth, labels = window.manual.truth, window.controls.params.truth_labels
    if (not isinstance(truth, dict) or len(axes) != LEVEL_COUNTS[window.frame.level]
            or truth.keys() != axes or labels.keys() != axes):
        return None
    try:
        values = {axis: float(truth[axis]) for axis in axes}
    except (TypeError, ValueError, OverflowError):
        return None
    if all(isfinite(value) and labels[axis].text() == f"{value:.8g}" for axis, value in values.items()):
        return values
    return None


def _publish_results(folder, *, truth, budget_used, seconds):
    """Write the contest files on the worker, without opening a session or reading widgets."""
    from titan_app.solvers.results import publish

    contest, histogram = publish(folder, truth=truth, budget_used=budget_used, seconds=seconds)
    for path in (contest, histogram):
        if not path.is_file():
            raise FileNotFoundError(f"Missing output {path}")
    warning = ""
    if (folder / "review.html").is_file():
        try:
            from titan_app.solvers.l1_review import build
            build(folder)
        except Exception as exc:
            warning = f"Files saved. Could not update Review fit. {exc}"
    return contest, histogram, warning


class _FitStatus(QLabel):
    """Keep the complete status available to accessibility tools and the tooltip."""

    def paintEvent(self, event):
        text = self.fontMetrics().elidedText(self.text(), Qt.ElideRight, self.contentsRect().width())
        with QPainter(self) as painter:
            painter.drawText(self.contentsRect(), Qt.AlignVCenter | Qt.AlignLeft, text)


class SolverPanel(QFrame):
    """The full-level solver shares the manual session and its one worker."""

    progress = Signal(int, int, str)
    published = Signal(object)

    def __init__(self, window):
        super().__init__()
        self.w = window
        self.root = HERE / "runs" / "solutions"
        self.fixed_schedule = None  # Set only by the paired practice worker.
        self.folder = self.case = None
        self._export = self.contest_path = self.histogram_path = None
        self.summary = ""
        self.solved = False
        self.stop = Event()
        self.running = False
        self.setObjectName("solverBar")
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(3)
        self._rows = [QHBoxLayout() for _ in range(4)]
        for row in self._rows:
            row.setSpacing(4)
            layout.addLayout(row)
        self._compact = self._mode = None
        self._launch = QWidget()
        line = QHBoxLayout(self._launch)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(4)
        self.match_button = QPushButton()
        self.match_button.setObjectName("primary")
        self.match_button.clicked.connect(self.toggle)
        line.addWidget(self.match_button)
        self.live_preview = QCheckBox("Live preview")
        self.live_preview.setChecked(True)
        self.live_preview.setToolTip(
            "Show the recorded image on the left and its Free Control simulation on the right. "
            "Live settings and provisional fits remain visible when images are off.")
        self.live_preview.toggled.connect(self._set_preview)
        self._previews = None
        self._readouts = {}
        self._live_source = ""
        self._free_status = None
        self._preview_timer = QTimer(self)
        self._preview_timer.setInterval(250)
        self._preview_timer.timeout.connect(self._refresh_preview)
        line.addWidget(self.live_preview)
        self._options = QWidget()
        options = QGridLayout(self._options)
        options.setContentsMargins(0, 0, 0, 0)
        options.setSpacing(4)
        self.profile = QComboBox()
        self.profile.addItems(["Full", "Compact", "Adaptive", "Standalone"])
        self.profile.setCurrentText("Standalone")
        self.profile.setToolTip(
            "Standalone runs the submitted L3 solver with mixed binning and up to one adaptive round. "
            "When limits allow, it takes 128 independent open-pupil images to check the C2 aperture position. "
            "It previews the final fit without local refinement. Full uses the longer scan. "
            "Compact includes an eight-amplitude gun sweep. "
            "Adaptive uses the first 51 Compact images to select C2 anchors during calibration. "
            "Changing profile restores its default number of local rounds.")
        self.profile.setAccessibleName("L3 scan profile")
        options.addWidget(self.profile, 0, 0)
        self.limit = QSpinBox()
        self.limit.setRange(COMPACT_MINIMUM, 100_000)
        self.limit.setValue(3000)
        self.limit.setPrefix("Cap ")
        self.limit.setToolTip(
            "L3 image ceiling including images already taken. The session time and weighted "
            "acquisition budgets may stop the scan earlier.")
        self.limit.valueChanged.connect(self.refresh)
        options.addWidget(self.limit, 0, 1)
        self.method = QComboBox()
        self.method.addItem("Baseline", "baseline")
        self.method.addItem("Paired", "paired")
        self.method.addItem("Multiscale", "multiscale")
        self.method.setAccessibleName("L3 local refinement method")
        self.method.setToolTip(
            "All three methods use Free Control after calibration, with no extra challenge images.\n"
            "Baseline varies several parameters together. Paired compares opposite lens approaches.\n"
            "Multiscale uses five points per scan. If the best point is at an edge, the scan moves "
            "its centre. For an interior point, it halves the step. Independent replays check the result.")
        self.method.currentIndexChanged.connect(self.refresh)
        options.addWidget(self.method, 0, 2)
        self.rounds = QSpinBox()
        self.rounds.setRange(0, 100)
        self.rounds.setPrefix("Local rounds ")
        self.rounds.setToolTip(
            "Maximum Free Control rounds after calibration. Multiscale selects one parameter per round "
            "and may scan it several times using saved images. "
            "Set to zero to preview the initial fit without changing it.")
        options.addWidget(self.rounds, 0, 3)
        self.rounds.valueChanged.connect(self.refresh)
        self.auto_exposure = QCheckBox("Auto exposure")
        self.auto_exposure.setToolTip(
            "Use the sample-out count rate to set equal exposures for matched steering pairs. "
            "Requires no extra camera images. Leave off for fixed-exposure comparisons.")
        options.addWidget(self.auto_exposure, 0, 4)
        self.compare_all = QCheckBox("Compare all")
        self.compare_all.setToolTip(
            "After the fit, replay every saved L3 frame in Free Control. This adds local simulation time "
            "and takes no extra challenge images. Stop during comparison to keep the completed fit. "
            "Open Review fit for the image comparisons.")
        self.compare_all.toggled.connect(self.refresh)
        options.addWidget(self.compare_all, 0, 5)
        # Keep the local matching controls independent of the standalone solver.
        self._local_options = (0, False, True)
        self._standalone_compare = False
        self.profile.currentTextChanged.connect(self._profile_changed)
        # A second text line fits beside the buttons even with progress active.
        self._status = QWidget()
        center = QVBoxLayout(self._status)
        center.setContentsMargins(0, 0, 0, 0)
        center.setSpacing(0)
        self.caption = _FitStatus()
        self.caption.setTextFormat(Qt.PlainText)
        self.caption.setObjectName("fitStatus")
        self.caption.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        center.addWidget(self.caption)
        status = QHBoxLayout()
        center.addLayout(status)
        self.bar = QProgressBar()
        self.bar.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.bar.setFixedHeight(5)
        self.bar.setTextVisible(False)
        self.bar.hide()
        status.addWidget(self.bar, 1)
        self.count = QLabel()
        self.count.setObjectName("muted")
        self._count_tip = ("New challenge images in this run. The count stops after calibration "
                           "and excludes Free Control trials.")
        self.count.setToolTip(self._count_tip)
        status.addWidget(self.count)
        self._actions = QWidget()
        buttons = QHBoxLayout(self._actions)
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(4)
        actions, exports = QHBoxLayout(), QHBoxLayout()
        buttons.addLayout(actions)
        buttons.addLayout(exports)
        self.decision_dialog = None
        self.decisions = QPushButton("Decisions")
        self.decisions.setToolTip("Follow L3 decisions live or browse a saved run.")
        self.decisions.clicked.connect(self.show_decisions)
        actions.addWidget(self.decisions)
        self.review = QPushButton("Review fit")
        self.review.clicked.connect(lambda: self.open_path(self.folder / "review.html"))
        actions.addWidget(self.review)
        self.histogram = QPushButton("Histogram")
        self.histogram.clicked.connect(lambda: self.open_path(self.histogram_path))
        self.histogram.hide()
        exports.addWidget(self.histogram)
        self.contest = QPushButton()
        self.contest.clicked.connect(lambda: self.open_path(self.contest_path))
        self.contest.hide()
        exports.addWidget(self.contest)
        self.output = QPushButton("Output folder")
        self.output.clicked.connect(lambda: self.open_path(self.output_path))
        actions.addWidget(self.output)
        self._reflow()
        self.clock = QTimer(self)
        self.clock.setInterval(1000)
        self.clock.timeout.connect(self.update_count)
        self.clock.timeout.connect(self._refresh_preview)
        window.counter_changed.connect(self.counter_event, Qt.QueuedConnection)
        self.progress.connect(self._show_progress, Qt.QueuedConnection)
        self.published.connect(self._published, Qt.QueuedConnection)

    def _reflow(self):
        # Measure in Qt logical pixels so switching level, screen or font also reflows.
        width = self.contentsRect().marginsRemoved(self.layout().contentsMargins()).width()
        compact = width < 1340
        if self._compact != compact:
            self._compact = compact
            self.setStyleSheet("QWidget { font-size: 12px; } QPushButton { padding: 4px 6px; }" if compact else "")
        gap = self._rows[0].spacing()
        # QSpinBox reserves extra editing width. Fit the widest valid value,
        # leaving space for the arrows, text margins and insertion cursor.
        for field in (self.limit, self.rounds):
            text = field.prefix() + str(field.maximum())
            field_width = field.fontMetrics().horizontalAdvance(text) + 36
            if field.minimumWidth() != field_width:
                field.setFixedWidth(field_width)

        options = self._options.layout()
        option_width = (self.profile.sizeHint().width() + self.limit.width() + self.method.sizeHint().width()
                        + self.rounds.width()
                        + self.auto_exposure.sizeHint().width() + self.compare_all.sizeHint().width()
                        + 5 * options.horizontalSpacing())
        wrap = option_width > width
        has_options = not self.profile.isHidden()
        launch, settings, status, actions = self._launch, self._options, self._status, self._actions
        # Keep a long contest filename legible even on a narrow split screen.
        buttons = actions.layout()
        natural = sum(buttons.itemAt(i).sizeHint().width() for i in range(2)) + buttons.spacing()
        direction = QBoxLayout.TopToBottom if natural > width else QBoxLayout.LeftToRight
        if buttons.direction() != direction:
            buttons.setDirection(direction)
        widths = {launch: launch.sizeHint().width(), settings: option_width,
                  status: self.count.fontMetrics().horizontalAdvance("100000 images   ·   160:00") + 32,
                  actions: actions.sizeHint().width()}
        # Independent rows avoid a wide control in one row squeezing a button
        # in another. Prefer a single line so both lens tables stay in view.
        controls = (launch, settings) if has_options else (launch,)
        layouts = (
            ((*controls, status, actions),),
            ((*controls, actions), (status,)),
            (controls, (status, actions)),
            ((launch, actions), (settings, status)),
            ((launch, actions), (settings,), (status,)),
            ((launch,), (settings,), (status, actions)),
        )
        rows = next((layout for layout in layouts
                     if all(sum(widths[item] for item in row) + gap * (len(row) - 1) <= width
                            for row in layout)), ((launch,), (settings,), (status,), (actions,)))
        if (rows, wrap) == self._mode:
            return
        self._mode = rows, wrap
        for i, widget in enumerate((self.rounds, self.auto_exposure, self.compare_all)):
            options.addWidget(widget, 1 if wrap else 0, i if wrap else i + 3)
        for row in self._rows:
            while row.count():
                row.takeAt(0)
        for row, widgets in zip(self._rows, rows):
            for widget in widgets:
                if widget is actions and status not in widgets:
                    row.addStretch()
                row.addWidget(widget, int(widget is status))
            if status not in widgets and actions not in widgets:
                row.addStretch()

    def event(self, event):
        result = super().event(event)
        if event.type() in (QEvent.Resize, QEvent.LayoutRequest) and hasattr(self, "_actions"):
            self._reflow()
        return result

    def _caption(self, text):
        self.caption.setText(text)
        self.caption.setToolTip(text)

    def clear(self):
        """A fresh session has its own exposures and solver result."""
        self.folder = self.case = None
        self._export = self.contest_path = self.histogram_path = None
        self.solved = False
        self.count.clear()
        self._clear_uncertainty()

    def _profile_changed(self, profile):
        if profile == "Standalone":
            self._local_options = (self.method.currentIndex(), self.auto_exposure.isChecked(),
                                   self.compare_all.isChecked())
            self.rounds.setValue(0)
            self.method.setCurrentIndex(0)
            self.auto_exposure.setChecked(False)
            self.compare_all.setChecked(self._standalone_compare)
        else:
            if self._local_options is not None:
                self._standalone_compare = self.compare_all.isChecked()
                method, auto, compare = self._local_options
                self._local_options = None
                self.method.setCurrentIndex(method)
                self.auto_exposure.setChecked(auto)
                self.compare_all.setChecked(compare)
            self.rounds.setValue(2 if profile == "Full" else 1)
        self.refresh()

    def refresh(self):
        w = self.w
        level, seed = w.level.currentText(), w.seed.value()
        matches = (level, seed) == self.case
        standalone = level == "L3" and self.profile.currentText() == "Standalone"
        self._options.setVisible(level == "L3")
        self.decisions.setVisible(level == "L3")
        self.decisions.setEnabled(not w.closing)
        for widget in (self.profile, self.limit, self.method, self.rounds, self.auto_exposure, self.compare_all):
            widget.setVisible(level == "L3")
            widget.setEnabled(not self.running and not w.busy and not w.closing
                              and not (standalone and widget in (self.method, self.rounds, self.auto_exposure))
                              and (widget is not self.method or self.rounds.value() > 0))
        button = self.match_button
        if self.running:
            button.setText("Stopping..." if self.stop.is_set() else f"Stop {level}")
            button.setAccessibleName(button.text())
            button.setEnabled(not self.stop.is_set() and not w.closing)
            button.setToolTip("Stop after the current step. Keep completed data in the output folder.")
        else:
            button.setText(f"Find && match {level}")
            preview_only = level == "L3" and self.rounds.value() == 0
            action = "preview the fit" if preview_only else "match recorded images"
            button.setAccessibleName(f"Find {level} parameters and {action} in Free Control")
            loaded = w._selection_loaded()
            count = w.session.counter
            shortfall = False
            if level == "L3" and loaded and count:
                ceiling = min(self.limit.value(), count.limit) if count.limit is not None else self.limit.value()
                minimum = FULL_MINIMUM if self.profile.currentText() == "Full" else COMPACT_MINIMUM
                shortfall = ceiling - count.used < minimum
            button.setEnabled(bool(loaded and count and count.can_acquire and w.right.frame is not None
                                   and not (shortfall or w.busy or w.free_busy or w.closing)))
            if shortfall:
                button.setToolTip(f"The initial L3 scan needs {minimum} more images.")
            elif not loaded:
                button.setToolTip(f"Load {level} / seed {seed} to begin.")
            elif w.right.frame is None:
                button.setToolTip("Prepare Free Control first.")
            elif not count or not count.can_acquire:
                button.setToolTip("No challenge acquisitions available.")
            else:
                local = ("Preview the initial fit in Free Control without refinement." if preview_only else
                         "Vary the fitted parameters in Free Control and compare with saved calibration images.")
                if standalone:
                    local = ("Run Standalone L3 with up to one adaptive round and a 128-image "
                             "open-pupil measurement when limits allow. "
                             "Preview the final fit in Free Control without local refinement.")
                if level == "L3" and not preview_only and self.method.currentData() == "multiscale":
                    local = ("Multiscale scans one parameter per round in Free Control and checks "
                             "the result against saved calibration images.")
                if level == "L3" and self.compare_all.isChecked():
                    local += " Then simulate every recorded frame for comparison."
                button.setToolTip(
                    f"Estimate all {LEVEL_COUNTS[level]} parameters. {local}\n"
                    "The challenge count stops after calibration. Unacquired edits are discarded.\n"
                    "Contest JSON is saved at each checkpoint. Hover over the image count for session limits.\n"
                    f"CPU budget up to {CPU_BUDGET} logical processors. Pause at {LIMIT}% system CPU or RAM.")
            if shortfall:
                if matches and (self.solved or self.contest_path is not None):
                    self._caption(self.summary)
                    self.count.show()
                else:
                    self._caption(f"Need {minimum} more images. Current session ceiling is {ceiling}.")
                    self.count.hide()
            elif not matches:
                self.count.hide()
                text = (("Ready to calibrate at 1K / 2K / 4K" if level == "L3" else "Ready to calibrate") if loaded
                        else f"Load {level} / seed {seed} to begin")
                self._caption(f"{text}   ·   {LEVEL_COUNTS[level]} parameters")
            else:
                self.count.show()
                self._caption(self.summary)
        self.review.setEnabled(self.solved and matches and self._export is None
                               and (self.folder / "review.html").is_file())
        if self._export is not None and matches:
            self._caption("Fit complete. Saving contest JSON and histogram…")
        self.contest.setVisible(matches and self.contest_path is not None)
        self.histogram.setVisible(self.solved and matches and self.histogram_path is not None)
        self.output_path = self.folder if matches else self.root
        self.output.setEnabled(self.output_path.is_dir())
        self.output.setToolTip(str(self.output_path))

    def show_decisions(self):
        first_open = self.decision_dialog is None
        if first_open:
            from titan_app.gui.decision_view import DecisionDialog

            self.decision_dialog = DecisionDialog(self.w)
        if (first_open or self.running) and self.case == ("L3", self.w.seed.value()):
            self.decision_dialog.set_folder(self.folder)
        self.decision_dialog.show()
        self.decision_dialog.raise_()
        self.decision_dialog.activateWindow()

    def open_path(self, path):
        if path is None or not path.exists() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            QMessageBox.warning(self.w, "Open solver output", f"Could not open {path}.")

    def _queue_results(self, axes):
        # The only input shared with the fitter is its already completed archive.
        w = self.w
        truth = _practice_reference(w, axes)
        self._export = w.pool.submit(_publish_results, self.folder, truth=truth,
                                     budget_used=getattr(w.session, "budget_used", None),
                                     seconds=getattr(w.session, "elapsed_seconds", None))
        self._export.add_done_callback(self.published.emit)

    @Slot(object)
    def _published(self, future):
        if future is not self._export:
            return
        self._export = None
        try:
            self.contest_path, self.histogram_path, warning = future.result()
        except Exception as exc:
            # The JSON is published atomically before drawing the optional chart.
            level, seed = self.case
            contest = self.folder / f"{level}_{seed}.json"
            if contest.is_file():
                self.contest_path = contest
                warning = f"Contest JSON saved. Could not save histogram. {exc}"
            else:
                warning = f"Fit retained. Could not export contest files. {exc}"
        if self.contest_path is not None:
            self.contest.setText(self.contest_path.name)
            self.contest.setToolTip(f"Open contest JSON\n{self.contest_path}")
        if self.histogram_path is not None:
            self.histogram.setToolTip(f"Open histogram\n{self.histogram_path}")
        if warning:
            self.summary = f"{warning}   ·   {self.summary}"
        self.refresh()

    def _clear_uncertainty(self):
        for controls in (self.w.controls, self.w.right.controls):
            controls.uncertainty.clear()

    def begin_preview(self):
        if self.running:
            self._clear_uncertainty()
        self._previews = PreviewBuffer()
        self._set_preview(self.live_preview.isChecked())
        return self._previews

    def end_preview(self):
        self._set_preview(False)
        self._previews = None
        if self.running:
            self._clear_uncertainty()
        for field, label in self._readouts.items():
            field.removeEventFilter(label)
            label.hide()
            label.deleteLater()
        self._readouts.clear()
        self._live_source = ""
        if self._free_status is not None:
            self.w.right.status.setText(self._free_status)
            self._free_status = None

    def _set_preview(self, enabled):
        if self._previews is None:
            return
        self._previews.enable(enabled)
        if enabled:
            self._preview_timer.start()
        else:
            self._preview_timer.stop()
            self.w.camera.clear_live()
            self.w.right.camera.clear_live()
            if self._free_status is not None and not self._readouts:
                self.w.right.status.setText(self._free_status)
                self._free_status = None

    def _reading(self, field, value, *, estimate=False):
        if field not in self._readouts:
            self._readouts[field] = _LiveValue(field, estimate)
        self._readouts[field].display(value)

    def _show_settings(self, settings, estimates):
        w = self.w
        if self._free_status is None:
            self._free_status = w.right.status.text()
        trial = None
        if settings is not None:
            number, cmd, trial, noise = settings
            for panel in (w.left, w.right):
                controls = panel.controls
                for name, field in controls.lens_inputs.items():
                    self._reading(field, cmd.lenses[name])
                if panel is w.right and trial is None:
                    continue  # Only the excitations are linked during challenge acquisition.
                for name, fields in controls.coil_inputs.items():
                    for field, value in zip(fields, cmd.deflectors[name]):
                        self._reading(field, value)
                self._reading(controls.specimen, "In" if cmd.specimen else "Out")
                self._reading(controls.ht, cmd.ht_volts)
                self._reading(panel.camera.exposure, cmd.exposure_ms)
                self._reading(panel.camera.binning, f"{cmd.binning} × {cmd.binning}")
            if noise is not None:
                self._reading(w.right.controls.noise, str(noise))
            mode = "Reference" if trial is not None else "Live commands"
            self._live_source = f"{mode} #{number}"
            if estimates is None and w.right.status.text() == self._free_status:
                w.right.status.setText("Live lens excitations   ·   Waiting for a fit")
        if estimates is not None:
            for controls in (w.controls, w.right.controls):
                if controls.parameters:
                    controls.uncertainty.set_fit(estimates, w.controls.parameters, live=True)
                for axis, field in controls.parameters.items():
                    if axis in estimates:
                        self._reading(field, estimates[axis], estimate=True)
                    elif trial is not None and controls.free:
                        name, key = axis
                        self._reading(field, initial_estimate(controls.design["nominal"][name], key), estimate=True)
            if estimates.sigmas:
                w.right.status.setText(f"{estimates.stage}   ·   Lower σ% means a tighter estimate")
            else:
                w.right.status.setText("Provisional fit   ·   Blue values update after each fit")
        if trial is not None:
            w.right.status.setText(f"Live simulation #{trial}   ·   Trial values, σ from fit")
        aperture = self._readouts.get(w.controls.parameters.get(("c2_aperture", "z_mm")))
        detail = f"C2 Z estimate {aperture.value:.6f} mm" if aperture else "Green values are live settings"
        w.status.setText("   ·   ".join(filter(None, [self._live_source, detail])))

    def _refresh_preview(self):
        if self._previews is None:
            return
        snapshot, settings, estimates = self._previews.take()
        if self.running and (settings is not None or estimates is not None):
            self._show_settings(settings, estimates)
        if snapshot is None:
            return
        challenge, free = snapshot
        if challenge is not None:
            self.w.camera.show_live(*challenge, reference=free is not None)
        if free is not None:
            if self._free_status is None:
                self._free_status = self.w.right.status.text()
                self.w.right.status.setText("Live simulation   ·   Controls remain unchanged")
            self.w.right.camera.show_live(*free)

    def toggle(self):
        w = self.w
        if self.running:
            self.cancel()
            return
        if not self.match_button.isEnabled() or w.stopped or w.closing or w.busy or w.free_busy:
            return
        level, seed = w.frame.level, w.frame.seed
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        folder = self.root / level / f"s{seed}_{stamp}"
        try:
            folder.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            QMessageBox.warning(w, "Cannot start solver", str(exc))
            return
        w.left.timer.stop()
        w.right.timer.stop()
        self.folder = folder
        self.case = level, seed
        self._export = self.contest_path = self.histogram_path = None
        if level == "L3" and self.decision_dialog is not None:
            self.decision_dialog.set_folder(folder)
        self.initial_count = self.used = w.session.counter.used
        self.started = monotonic()
        self._start_tabs = w.controls.tabs.currentIndex(), w.right.controls.tabs.currentIndex()
        self.running = True
        self.solved = False
        self.stop.clear()
        self.count.setToolTip(self._count_tip)
        self.count.show()
        self.update_count()
        self.clock.start()
        self.bar.setRange(0, 0)
        self.bar.show()
        self._caption(f"Starting {level} calibration for seed {seed}")
        w._run("solve", f"Solving {level} / seed {seed}", _run_solver,
               w.session, folder, self.progress.emit, self.stop, self.limit.value(),
               self.rounds.value() if level == "L3" else 2,
               self.profile.currentText() if level == "L3" else None,
               (w.frame, w.frame_directions.copy()), self.fixed_schedule,
               level == "L3" and self.auto_exposure.isChecked(),
               level == "L3" and self.compare_all.isChecked(),
               self.method.currentData() if level == "L3" else "baseline")

    def cancel(self):
        if self.running:
            self.stop.set()
            self.end_preview()
            self.refresh()
            self._caption("Stopping after the current step. Completed data will be kept.")

    @Slot(object)
    def counter_event(self, counter):
        if self.running and counter is not None:
            self.used = counter.used
            self.update_count()

    def update_count(self):
        minutes, seconds = divmod(int(monotonic() - self.started), 60)
        n = self.used - self.initial_count
        unit = "image" if n == 1 else "images"
        session = self.w.session
        guard = getattr(session, "run_guard", None)
        if self.running and guard is not None:
            # Read the worker's last public counters without calling the camera from Qt.
            used = session.budget_used
            paid = f"{used:.3f}" if used is not None else "unknown"
            self.count.setToolTip(
                f"{self._count_tip}\nFull acquisitions charged {paid} / {guard.budget:g}\n"
                f"Session ceiling {guard.limit:g} s, including {guard.reserve:g} s reserved for output.\n"
                f"Latest checkpoint  {guard.stage}\n{guard.output}")
        elif not self.running:
            self.count.setToolTip(self._count_tip)
        self.count.setText(f"{n} {unit}   ·   {minutes:02d}:{seconds:02d}")

    @Slot(int, int, str)
    def _show_progress(self, done, total, message):
        if not self.running or self.stop.is_set():
            return
        if total > 0:
            self.bar.setRange(0, max(total, done))
            self.bar.setValue(done)
            message = f"{message}   ·   {done} / {total}"
        else:
            self.bar.setRange(0, 0)
        self._caption(message)

    def _display(self, frame):
        if frame is not None:
            if (frame.level, frame.seed) != self.case:
                raise ValueError("The captured image belongs to another challenge.")
            self.w._display_frame(frame)

    def _show_checkpoint(self, stage):
        """Offer the saved contest file without applying a partial fit to the controls."""
        level, seed = self.case
        path = self.folder / f"{level}_{seed}.json"
        if not path.is_file():
            return
        label = stage or "Checkpoint"
        if label == "Public design":
            label += " (nominal values only)"
        self.contest_path = path
        self.contest.setText(path.name)
        self.contest.setToolTip(f"{label}\n{path}")
        self.summary = f"{label} saved. {self.summary}"

    def finish(self, future):
        """Commit only a complete fit. A partial run still advances the real camera."""
        w = self.w
        stage = None
        try:
            result = future.result()
            stage = getattr(result, "checkpoint_stage", None)
            if result.stopped:
                self._display(result.frame)
                reason = getattr(result, "scan_note", "") or "Completed data kept."
                self.summary = f"Stopped. {reason} Estimates unchanged."
                self._show_checkpoint(stage)
                return
            note = getattr(result, "scan_note", "")
            if result.submission is None and note:
                self._display(result.frame)
                self.summary = note
                self._show_checkpoint(stage)
                return
            values = _estimates(result.submission, w)
            if result.preview is None or not result.match or result.preview.challenge is not w.frame:
                raise ValueError("The fitted view does not match the selected reference image.")
            w.apply_scan(None)
            with QSignalBlocker(w.controls):
                w.controls.set_parameters(values)
            # Leave a tab chosen during the run open for the final reading.
            if w.controls.tabs.currentIndex() == self._start_tabs[0]:
                w.controls.tabs.setCurrentIndex(3)
            if w.right.controls.tabs.currentIndex() == self._start_tabs[1]:
                w.right.controls.tabs.setCurrentIndex(0)
            # Queue publication before the final preview save on the same worker.
            # The GUI remains responsive and a completed preview includes its files.
            if (self.folder / "submission.json").is_file():
                try:
                    self._queue_results(values.keys())
                except Exception as exc:
                    note = f"Fit retained. Could not start export. {exc} {note}".strip()
            w.show_solution_preview(result.preview, values)
            report = result.match
            status = "Refined" if report["accepted"] else "Initial fit retained"
            if self.case[0] == "L3" and self.profile.currentText() == "Standalone" and self.fixed_schedule is None:
                status = "Standalone fit"
            comparison = getattr(result, "comparison", None)
            if comparison:
                summary = f"{comparison['compared']}/{comparison['n_frames']} images compared"
                if comparison.get("mean_loss") is not None:
                    summary += f" / mean SSE {comparison['mean_loss']:.4g}"
                status = f"{summary}   ·   {status}"
            method = report.get("method")
            if method in ("paired", "multiscale"):
                status = f"{method.capitalize()} / {status}"
            if note:
                status = f"{note}   ·   {status}"
            self.summary = (f"{status}   ·   {len(values)} parameters   ·   "
                            f"{result.preview.simulations} local simulations")
            raw_sse = report.get("metric") == "raw_sse"
            if report.get("loss_after") is not None:
                label = "Raw SSE" if raw_sse else "Image loss"
                self.summary += f"   ·   {label} {report['loss_before']:.5g} → {report['loss_after']:.5g}"
            if report.get("objective_after") is not None:
                label = "Joint SSE" if raw_sse else "Joint RMS"
                self.summary += (f"   ·   {label} across {1 + len(report['fit_indices'])} views "
                                 f"{report['objective_before']:.5g} → {report['objective_after']:.5g}")
            # A match can reject its last trial. Review only the accepted widths.
            fit = EstimateSnapshot(result.submission["estimates"], stage="Final fit")
            w.controls.uncertainty.set_fit(fit, values, live=False)
            if w.right.frame is not None:
                w.right.controls.uncertainty.set_fit(fit, values, live=False)
            self.solved = True
            if stage and self._export is None:
                self._show_checkpoint(stage)
        except Exception as exc:
            detail = traceback.format_exc()
            try:
                (self.folder / "error.log").write_text(detail, encoding="utf-8")
                self.summary = "Calibration failed. See error.log in the output folder."
            except OSError:
                print(detail, file=sys.stderr)
                self.summary = "Calibration failed. Could not save the error log."
            self._show_checkpoint(getattr(exc, "checkpoint_stage", stage))
            self._display(getattr(exc, "frame", None))
            raise
        finally:
            self.running = False
            self.clock.stop()
            self.bar.hide()
            if not self.solved:
                w.right.timer.stop()
            if w.session.counter is not None:
                self.used = w.session.counter.used
            self.update_count()
