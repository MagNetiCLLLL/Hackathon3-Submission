"""Launch the Titan 300 simulator desktop for challenges L1, L2 and L3."""

import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from functools import partial
from itertools import chain
from pathlib import Path
from threading import Event
from time import perf_counter
from uuid import uuid4

from PySide6.QtCore import QDir, QLocale, QSignalBlocker, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
    QPushButton, QScrollArea, QSpinBox, QSplitter, QStyle, QTabBar, QToolButton, QVBoxLayout, QWidget,
)

from titan_app.gui.camera import Camera, frame_comparison
from titan_app.free_model import FreeModel
from titan_app.free_preview import SolutionPreview
from titan_app.gui.controls import Choice, Controls, StepSize
from titan_app.environment import ASSETS, HERE
from titan_app.gui.manual import ManualTools, capture, lens_directions, save_capture
from titan_app.workflows.scan import run_scan
from titan_app.gui.scan_setup import ScanSetup
from titan_app.gui.scan_review import ScanReview
from titan_app.gui.solver_panel import SolverPanel
from titan_app.titan import DEFAULT_LEVEL, DEFAULT_SEED, LEVEL_COUNTS, TitanSession, normalised_directions


def column_icon():
    pixmap = QPixmap(72, 72)
    pixmap.fill(Qt.transparent)
    with QPainter(pixmap) as painter:
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setBrush(QColor("#106963"))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(0, 0, 72, 72, 17, 17)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor("#b1f3e1"), 3))
        painter.drawLine(36, 9, 36, 63)
        painter.setPen(QPen(QColor("white"), 3))
        for y in (17, 30, 43):
            painter.drawEllipse(15, y, 42, 12)
    return QIcon(pixmap)


class ColumnPanel(QFrame):
    """The same detector and command layout for two independent columns."""

    def __init__(self, header, free=False):
        super().__init__()
        self.setObjectName("freePanel" if free else "workspace")
        self.frame = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(header)
        self.header = header
        self.expand = QToolButton()
        self.expand.setAutoRaise(True)
        header.layout().addWidget(self.expand)
        self.stack = QSplitter(Qt.Vertical)
        self.stack.setChildrenCollapsible(False)
        self.stack.setHandleWidth(12)
        self.camera = Camera(free)
        self.controls = Controls(free)
        self.stack.addWidget(self.camera)
        self.stack.addWidget(self.controls)
        self.stack.setSizes([385, 475])
        # Splitter size hints omit internal margins. Let the outer layout
        # reserve them so neither child can be squeezed below its minimum.
        self.content = QVBoxLayout()
        self.content.setContentsMargins(12, 12, 12, 0)
        self.content.addWidget(self.stack)
        layout.addLayout(self.content, 1)
        foot = self.footer = QHBoxLayout()
        foot.setContentsMargins(15, 7, 15, 8)
        self.status = QLabel()
        self.status.setObjectName("status")
        self.status.setWordWrap(True)
        foot.addWidget(self.status, 1)
        if free:
            backend = QLabel("Lens excitations linked")
            backend.setObjectName("muted")
            backend.setToolTip("Lens excitations always follow the current inputs on the left, including pending edits.")
            foot.addWidget(backend)
            foot.addSpacing(9)
            self.browse = QPushButton("Browse pairs…")
            foot.addWidget(self.browse)
        else:
            self.review = QPushButton("Review")
            self.review.hide()
            foot.addWidget(self.review)
            self.scan = QPushButton("Scan setup")
            self.scan.setObjectName("primary")
            foot.addWidget(self.scan)
        layout.addLayout(foot)

    def set_density(self, compact, single):
        header = self.header.layout()
        header.setContentsMargins(*((8, 4, 8, 4) if compact else (12, 13, 12, 13)))
        header.setSpacing(5 if compact else 8)
        self.tools.setContentsMargins(*((8, 3, 8, 3) if compact else (12, 6, 12, 6)))
        self.tools.setSpacing(5 if compact else 7)
        gap = 6 if compact else 12
        self.content.setContentsMargins(gap, gap, gap, 0)
        self.stack.setHandleWidth(gap)
        self.footer.setContentsMargins(*((8, 3, 8, 3) if compact else (15, 7, 15, 8)))
        self.controls.set_compact(compact)
        self.camera.set_density(compact, single)

    def commands(self):
        return self.controls.commands(self.camera.exposure.value(), self.camera.binning.currentData())

    def step_sizes(self, include_inactive=False):
        return {**self.controls.step_sizes(include_inactive),
                "camera.exposure_ms": self.camera.exposure.singleStep()}

    def set_steps(self, steps):
        self.controls.set_steps(steps)
        if "camera.exposure_ms" in steps:
            self.camera.exposure.step_box.setValue(steps["camera.exposure_ms"])

    def set_commands(self, commands):
        with QSignalBlocker(self.controls), QSignalBlocker(self.camera):
            self.controls.set_commands(commands)
            self.camera.set_commands(commands)

    def set_editable(self, enabled):
        for widget in (self.controls, self.camera.exposure, self.camera.binning, self.camera.acquire):
            widget.setEnabled(enabled)


class Window(QMainWindow):
    completed = Signal(object)
    free_completed = Signal(object)
    scan_progress = Signal(int, int, str, str)
    counter_changed = Signal(object)
    dataset_progress = Signal(int, int)

    def __init__(self, *, prompt_scan=False, save_dir=None):
        super().__init__()
        self.prompt_scan = prompt_scan
        self.setWindowTitle("Titan 300  ·  Column simulator")
        self.setWindowIcon(column_icon())
        self.setMinimumSize(640, 360)
        self.compact_style = (ASSETS / "compact.qss").read_text(encoding="utf-8")
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="titan")
        self.session = TitanSession(on_counter=self.counter_changed.emit)
        self.completed.connect(self._finished, Qt.QueuedConnection)
        self.frame = None
        self.busy = self.closing = self.stopped = False
        self.connected = False
        self.scan_plan = self.scan_folder = None
        self.scan_tab = 0
        self.scan_stop = Event()
        self.scan_progress.connect(self._progress, Qt.QueuedConnection)
        self.dataset_progress.connect(self._dataset_progress, Qt.QueuedConnection)
        self.dataset_folder = None
        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(5)
        viewport = self.viewport = QScrollArea()
        viewport.setFrameShape(QFrame.NoFrame)
        viewport.setWidgetResizable(True)
        viewport.setWidget(self.splitter)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.pane_tabs = QTabBar()
        self.pane_tabs.setObjectName("paneTabs")
        self.pane_tabs.addTab("Titan 300")
        self.pane_tabs.addTab("Free Control")
        self.pane_tabs.hide()
        layout.addWidget(self.pane_tabs)
        layout.addWidget(viewport, 1)
        self.setCentralWidget(body)

        self.left = ColumnPanel(self._header())
        self.right = ColumnPanel(self._free_header(), free=True)
        self.camera = self.left.camera
        self.camera.viewer.share_scale(self.right.camera.viewer)
        self.camera.live_view.share_scale(self.right.camera.live_view)
        self.counter_changed.connect(self.camera.show_counter, Qt.QueuedConnection)
        self.controls = self.left.controls
        self.status = self.left.status
        self.splitter.addWidget(self.left)
        self.splitter.addWidget(self.right)
        self.splitter.setSizes([740, 740])
        self._density = None
        self._expanded = False
        self._split_sizes = [740, 740]
        self.left.expand.clicked.connect(partial(self._toggle_pane, 0))
        self.right.expand.clicked.connect(partial(self._toggle_pane, 1))
        self.pane_tabs.currentChanged.connect(self._show_panes)
        self.model = FreeModel()
        self.lens_link = (None, None)
        self.normalised_link = None
        self.free_busy = False
        self.free_count = 0
        self.match_reference = None
        self.showing_reference = False
        self.manual = ManualTools(self, save_dir)
        self.solver = SolverPanel(self)
        layout.addWidget(self.solver)
        self.free_completed.connect(self._free_finished, Qt.QueuedConnection)
        self.right.camera.acquire_requested.connect(self.simulate)
        self.right.controls.reset_requested.connect(self.reset_free_commands)
        self.right.controls.edited.connect(partial(self.manual.edited, self.right))
        self.right.camera.edited.connect(partial(self.manual.edited, self.right))
        self.controls.import_button.clicked.connect(self.import_free_parameters)
        self.left.scan.clicked.connect(self.scan_setup)
        self.left.review.clicked.connect(self.review_scan)
        self.right.browse.clicked.connect(self.browse_pairs)

        self.controls.reset_requested.connect(self.reset)
        self.controls.normalisation.currentIndexChanged.connect(self._change_normalisation)
        self.controls.normalise.clicked.connect(self.normalise_lenses)
        self.camera.acquire_requested.connect(self.acquire)
        self.controls.edited.connect(self._sync_lenses)
        self.controls.edited.connect(partial(self.manual.edited, self.left))
        self.camera.edited.connect(partial(self.manual.edited, self.left))
        self.controls.estimates_edited.connect(self._edit_estimate)
        self.seed.valueChanged.connect(self._update_status)
        self.level.currentTextChanged.connect(self._update_status)
        self.status.setText("Choose one level and seed, then click Load.")
        self.right.status.setText("Load a challenge to start Free Control.")
        self.right.set_editable(False)
        self.fresh_button.setEnabled(False)
        self._enable()
        self._scan_label()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "solver"):
            self._arrange()

    def _toggle_pane(self, index):
        self._expanded = not self._expanded
        self._arrange(index)

    def _arrange(self, index=None):
        # Qt has already applied the monitor's scale factor. Change layout
        # only at a breakpoint, preserving live inputs and splitter positions.
        narrow = self.width() < 1180 or self.height() < 645
        single = narrow or self._expanded
        compact = single or self.width() < 1400 or self.height() < 850
        if self._density == (compact, single, narrow):
            return
        was_single = not self.pane_tabs.isHidden()
        if single and not was_single and self._density is not None:
            self._split_sizes = self.splitter.sizes()
            if index is None:
                focus = self.focusWidget()
                index = int(focus is not None and self.right.isAncestorOf(focus))
            self.pane_tabs.setCurrentIndex(index)
        if self._density is None or self._density[0] != compact:
            self.viewport.setStyleSheet(self.compact_style if compact else "")
        self._density = (compact, single, narrow)
        self.pane_tabs.setVisible(single)
        self.logo.setVisible(not compact)
        self.free_title.setMinimumHeight(26 if compact else 34)
        icon = QStyle.SP_TitleBarNormalButton if single else QStyle.SP_TitleBarMaxButton
        label = "Show both panes" if single else "Expand this pane"
        for panel in (self.left, self.right):
            panel.expand.setVisible(not narrow)
            panel.expand.setIcon(self.style().standardIcon(icon))
            panel.expand.setToolTip(label)
            panel.expand.setAccessibleName(label)
            panel.set_density(compact, single)
        self._show_panes()
        if not single and was_single:
            self.splitter.setSizes(self._split_sizes)

    def _show_panes(self):
        single = not self.pane_tabs.isHidden()
        self.left.setVisible(not single or self.pane_tabs.currentIndex() == 0)
        self.right.setVisible(not single or self.pane_tabs.currentIndex() == 1)

    def _header(self):
        header = QFrame()
        header.setObjectName("header")
        row = QHBoxLayout(header)
        row.setContentsMargins(12, 13, 12, 13)
        row.setSpacing(8)
        logo = self.logo = QLabel()
        logo.setPixmap(self.windowIcon().pixmap(34, 34))
        row.addWidget(logo)
        title = QLabel("Titan 300")
        title.setObjectName("title")
        row.addWidget(title)
        row.addStretch()
        row.addWidget(QLabel("Level"))
        self.level = Choice()
        self.level.addItems(list(LEVEL_COUNTS))
        self.level.setCurrentText(DEFAULT_LEVEL)
        self.level.setMinimumWidth(67)
        self.level.setToolTip("Choose the challenge level independently of the seed, then click Load.")
        row.addWidget(self.level)
        row.addWidget(QLabel("Seed"))
        self.seed = QSpinBox()
        self.seed.setRange(0, 2_147_483_647)
        self.seed.setToolTip("Challenge seed   ·   GUI range   0 to 2147483647\n"
                             "Practice   0 to 999\nBlind   1000 and above")
        self.seed.setValue(DEFAULT_SEED)
        self.seed.setFixedWidth(108)
        row.addWidget(self.seed)
        row.addWidget(StepSize(self.seed, "Challenge seed", inline=True))
        self.load_button = QPushButton("Load")
        self.load_button.setToolTip("Acquire one reference in a fresh session. L3 approaches from zero.")
        self.load_button.clicked.connect(self.load)
        row.addWidget(self.load_button)
        self.restore_button = QPushButton("Restore seed")
        self.restore_button.setToolTip("Restart the last loaded level and seed with their initial settings.")
        self.restore_button.clicked.connect(self.restore)
        row.addWidget(self.restore_button)
        return header

    def _free_header(self):
        header = QFrame()
        header.setObjectName("header")
        row = QHBoxLayout(header)
        row.setContentsMargins(14, 13, 14, 13)
        row.setSpacing(8)
        title = self.free_title = QLabel("Free Control")
        title.setObjectName("title")
        title.setMinimumHeight(34)
        row.addWidget(title)
        row.addStretch()
        self.copy_button = QPushButton("Read left")
        self.copy_button.setToolTip("Lenses follow the left pane. Copy deflectors, specimen, HT, exposure and binning once.")
        self.copy_button.clicked.connect(self.copy_commands)
        row.addWidget(self.copy_button)
        self.use_button = QPushButton("Use estimates")
        self.use_button.setToolTip("Read left commands and estimates. Set known parameters to nominal values.")
        self.use_button.clicked.connect(self.use_estimates)
        row.addWidget(self.use_button)
        self.fresh_button = QPushButton("Reset model")
        self.fresh_button.setToolTip("Restart with nominal physical parameters and the current linked lenses.")
        self.fresh_button.clicked.connect(self.start_free)
        row.addWidget(self.fresh_button)
        return header

    def _links(self):
        self.manual.enable()
        self.solver.refresh()
        self.controls.normalise.setEnabled(not self.free_busy and bool(self.lens_branch()))
        linked = (not self.busy and not self.free_busy and self._selection_loaded()
                  and self.right.frame is not None)
        for button in (self.copy_button, self.use_button, self.controls.import_button):
            button.setEnabled(linked)
        self.right.browse.setEnabled(linked)
        scanning = self.busy and self.operation in ("scan", "dataset")
        self.left.scan.setEnabled((not self.busy and not self.free_busy and self._selection_loaded())
                                  or (scanning and not self.scan_stop.is_set()))
        self.left.review.setEnabled(not self.busy and self._selection_loaded())
        if self.prompt_scan and linked and not self.closing:
            self.prompt_scan = False
            QTimer.singleShot(0, self.scan_setup)

    def scan_setup(self):
        if self.busy:
            if self.operation in ("scan", "dataset"):
                self.scan_stop.set()
                self.left.scan.setEnabled(False)
                self.left.scan.setText("Finishing pairs" if self.operation == "dataset" else "Stopping after axis")
            return
        if not self._selection_loaded() or self.free_busy:
            return
        self.left.timer.stop()
        self.right.timer.stop()
        dialog = ScanSetup(self)
        if dialog.exec():
            self.scan_tab = dialog.tabs.currentIndex()
            self.apply_scan(dialog.plan)
            if dialog.dataset_options:
                self.start_dataset(dialog.dataset_options)
            elif dialog.run_kind:
                self.start_scan(dialog.run_kind)
        dialog.deleteLater()

    def apply_scan(self, plan):
        self.left.timer.stop()
        self.controls.set_scan_locks(None)
        self.scan_plan = plan
        if plan:
            with QSignalBlocker(self.controls):
                self.controls.set_parameters(plan.parameters)
            self.left.set_commands(plan.commands)
            self.controls.set_scan_locks(plan)
            self._sync_lenses()
        self._scan_label()
        self._update_status()

    def _scan_label(self):
        plan = self.scan_plan
        counts = f"  ·  Controls {len(plan.control_steps)}  /  Model {len(plan.model_steps)}" if plan else ""
        self.left.scan.setText("Scan setup" + counts)
        self.left.scan.setToolTip("Choose acquisition controls and local model parameters separately. "
                                  "Edit fixed values or release the locks here.")

    def start_scan(self, kind):
        if not self._selection_loaded() or self.busy or self.free_busy or not self.scan_plan:
            return
        # Manual edits to unlocked centers made after Apply belong to the next run.
        plan = replace(self.scan_plan, commands=self._commands(), parameters=self.controls.parameter_values())
        if (plan.level, plan.seed) != (self.frame.level, self.frame.seed):
            raise ValueError("The scan setup belongs to a different session.")
        self.scan_stop.clear()
        self.scan_kind = kind
        self.left.scan.setText("Stop after axis")
        run = partial(run_scan, plan, kind, self.session if kind == "control" else None,
                      lens_history=tuple(self.session.lens_history), normalisation=self.lens_branch(),
                      progress=self.scan_progress.emit, stop=self.scan_stop)
        self._run("scan", "Checking the scan settings.", run)

    def _progress(self, count, total, name, key):
        if self.busy and self.operation == "scan":
            label = "Acquisition" if self.scan_kind == "control" else "Simulation"
            self.status.setText(f"{label} {count} / {total}   ·   {name}.{key}")

    def start_dataset(self, options):
        if self.busy or self.free_busy or not self._selection_loaded() or not self.scan_plan:
            return
        from titan_app.pairs.pair_dataset import generate

        plan = self.scan_plan
        if (plan.level, plan.seed) != (self.frame.level, self.frame.seed):
            raise ValueError("The training setup belongs to a different session.")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        folder = HERE / "runs" / "datasets" / f"{plan.level}_{stamp}"
        self.scan_stop.clear()
        self.left.scan.setText("Stop after pairs")
        history = tuple(self.session.lens_history)
        if self.lens_branch():
            # The dataset worker replays public moves before its first local render.
            endpoint = 0. if self.lens_branch() > 0 else 2.
            history += tuple((n, endpoint) for n, v in self._commands().lenses.items() if 0 < v < 2)
        run = partial(generate, plan.level, folder, active=list(plan.model_steps),
                      commands=self._commands(), centers=self.controls.parameter_values(),
                      history=history, stop=self.scan_stop,
                      progress=self.dataset_progress.emit, **options)
        self._run("dataset", "Preparing local training pairs.", run)

    def _dataset_progress(self, count, total):
        if self.busy and self.operation == "dataset":
            self.status.setText(f"Local pairs {count} / {total}   ·   {2*count} images saved")

    def browse_pairs(self):
        directory = QFileDialog.getExistingDirectory(self, "Open a paired dataset",
                                                     str(HERE / "runs" / "datasets"))
        if directory:
            self.review_pairs(Path(directory))

    def review_pairs(self, folder):
        from titan_app.gui.pair_review import TrainingReview
        try:
            review = TrainingReview(folder, self)
            if review.level != self.frame.level:
                review.deleteLater()
                raise ValueError(f"Choose a dataset for the loaded {self.frame.level} challenge.")
            if review.exec() and review.selected is not None:
                with QSignalBlocker(self.right.controls):
                    self.right.controls.set_parameters(review.selected)
                self.right.set_commands(self.linked_commands(review.commands))
                self.manual.edited(self.right)
            review.deleteLater()
        except (ValueError, KeyError, IndexError, OSError) as exc:
            QMessageBox.warning(self, "Cannot open training pairs", str(exc))

    def review_scan(self):
        if self.dataset_folder is not None:
            self.review_pairs(self.dataset_folder)
            return
        if self.scan_folder:
            try:
                review = ScanReview(self.scan_folder, self)
                review.setAttribute(Qt.WA_DeleteOnClose)
                review.show()
            except (ValueError, OSError) as exc:
                QMessageBox.warning(self, "Review unavailable", str(exc))

    def _mark_targets(self):
        if self.connected and self.right.frame is not None:
            self.use_button.setText(f"Use {self.frame.level} estimates")
            self.right.controls.mark_targets(self.frame.level, self.controls.parameters)

    def lens_branch(self):
        return self.controls.normalisation.currentData() if self.connected and self.frame.level == "L3" else 0

    def _change_normalisation(self):
        # A choice can update the local preview without charging the challenge camera.
        self.left.timer.stop()
        self._sync_lenses()
        self._update_status()

    def normalise_lenses(self):
        branch = self.lens_branch()
        if not branch or not self._selection_loaded() or self.busy or self.free_busy:
            return
        self._run("normalise", "Normalising lenses without exposure.",
                  self.session.normalise_lenses, self._commands().lenses, branch)

    def _sync_lenses(self, *, displayed=False):
        """Mirror staged lens commands without overwriting any independent local inputs."""
        if not self.connected:
            return
        lenses = self._commands().lenses
        if displayed:
            # Reset and historical solver references retain their actual branches.
            directions = self.frame_directions.copy()
        elif self.lens_branch():
            directions = normalised_directions(lenses, self.lens_branch())
        else:
            # A no-exposure move can leave the live column ahead of the displayed frame.
            directions = lens_directions(lenses, chain(self.session.lens_history, lenses.items()))
        same = lenses == self.frame.commands.lenses and directions == self.frame_directions
        self.right.controls.show_lens_link(self.frame.level, lenses, directions, same)
        if self.lens_link == (lenses, directions):
            return
        self.lens_link = lenses, directions
        if self.right.frame is not None:
            self.right.controls.set_lenses(lenses)
            self.manual.edited(self.right)

    def linked_commands(self, commands):
        """Keep the left lens snapshot authoritative for imports and queued renders."""
        lenses, _ = self.lens_link
        return replace(commands, lenses=lenses) if lenses is not None else commands

    def copy_commands(self):
        self.right.set_commands(self._commands())
        self.manual.edited(self.right)

    def use_estimates(self):
        # Copy the entire candidate, including fixed estimates. Other parameters revert to design.
        with QSignalBlocker(self.right.controls):
            self.right.controls.set_parameters(self.controls.parameter_values())
        self.copy_commands()

    def import_free_parameters(self):
        with QSignalBlocker(self.controls):
            self.controls.set_parameters(self.right.controls.parameter_values())

    def _edit_estimate(self, axis):
        # Estimates belong to the local model only, never to the challenge controls.
        if (self._selection_loaded() and self.right.frame is not None and self.right.auto.isChecked()
                and (not self.free_busy or self.free_action == "simulate")):
            with QSignalBlocker(self.right.controls):
                self.right.controls.parameters[axis].set_input_value(self.controls.parameters[axis].input_value())
            self.manual.edited(self.right)

    def _free_inputs(self):
        controls = self.right.controls
        noise = controls.noise.value()
        return (self.linked_commands(self.right.commands()), controls.parameter_values(),
                None if noise < 0 else noise, self.lens_link[1])

    def _update_free_status(self):
        if self.free_busy or self.right.frame is None:
            return
        if self._free_inputs() != self.applied_free:
            msg = "Auto simulation queued" if self.right.timer.isActive() else "Click Simulate image"
            self.right.status.setText(f"Pending changes   ·   {msg}")
        elif self.connected and (self.right.frame.commands.lenses != self.frame.commands.lenses or
                                 (self.frame.level == "L3" and self.applied_free[3] != self.frame_directions)):
            self.right.status.setText("Preview   ·   The left image has different lens settings.")
        elif self.manual.recalled:
            self.right.status.setText(f"Saved point   ·   {self.manual.recalled}")
        elif self.match_reference is not None and self.right.frame.shot["image"].any():
            seed, count = self.match_reference
            self.right.status.setText(
                f"Fitted model   /   Seed {seed}, frame {count}   /   Simulation {self.free_count}")
        elif not self.right.frame.shot["image"].any():
            self.right.status.setText("No detected electrons   ·   Check the column settings.")
        else:
            self.right.status.setText(
                f"Ready   ·   Simulation {self.right.frame.count}   ·   {self.free_elapsed:.2f} s")

    def _begin_free(self, action):
        self.right.timer.stop()
        self.right.changed = False
        self.free_busy = True
        self.free_action = action
        self.fresh_button.setEnabled(False)
        if action != "simulate":
            self.right.set_editable(False)
        else:
            self.right.camera.acquire.setEnabled(False)
            self.right.controls.reset.setEnabled(False)
        self._links()
        messages = {"start": "Building the nominal column…", "match": "Saving the fitted image…"}
        self.right.status.setText(messages.get(action, "Simulating…"))
        self.free_started = perf_counter()

    def _free_run(self, action, function, *args):
        if self.free_busy or self.stopped or self.closing or self.solver.running:
            return
        self._begin_free(action)
        context = self.manual.context(True, action)
        if action != "start":
            context["display_count"] = self.free_count + 1
        self.submitted_free = args if action == "simulate" else None
        future = self.pool.submit(capture, self.manual.store, context, self.model, function, args)
        future.add_done_callback(self.free_completed.emit)

    def show_solution_preview(self, preview: SolutionPreview, values):
        """Restore the reference and publish the fitted image, even with auto off."""
        ref = preview.challenge
        if (self.free_busy or self.right.frame is None or not self._selection_loaded()
                or (ref.level, ref.seed) != (self.frame.level, self.frame.seed)
                or self.session.counter is None or not 0 < ref.count <= self.session.counter.used
                or values.keys() != self.controls.parameters.keys()):
            raise ValueError("The fitted image cannot be applied to the current session.")
        self.left.timer.stop()
        self.left.changed = False
        self.lens_link = ref.commands.lenses, preview.directions.copy()
        self._display_frame(ref, reference_directions=preview.directions)
        self.camera.show_counter(self.session.counter)
        panel = self.right
        panel.set_commands(ref.commands)
        with QSignalBlocker(panel.controls):
            # Free Control represents the full column, including known parameters.
            panel.controls.set_parameters(values)
            panel.controls.noise.setValue(preview.noise_seed)
        self._begin_free("match")
        self.submitted_free = self._free_inputs()
        sim = replace(preview.simulation, count=self.free_count + preview.simulations)
        context = self.manual.context(True, "match")
        context.update(physical=self.submitted_free[1], lens_directions=preview.directions.copy(),
                       noise_seed=preview.noise_seed, sampling_seed=preview.noise_seed,
                       reference_count=ref.count, solver_simulations=preview.simulations)
        future = self.pool.submit(save_capture, self.manual.store, context, sim, sim)
        future.add_done_callback(self.free_completed.emit)

    def start_free(self):
        self._free_run("start", self.model.start, *self.lens_link)

    def simulate(self):
        self._free_run("simulate", self.model.acquire, *self._free_inputs())

    def reset_free_commands(self):
        self._free_run("reset", self.model.reset, self.right.controls.parameter_values(), *self.lens_link)

    @Slot(object)
    def _free_finished(self, future):
        error = None
        try:
            item = future.result()
            result = item.result
            if self.free_action == "start":
                design, result = result
                with QSignalBlocker(self.right.controls):
                    self.right.controls.populate(design)
            if self.free_action in ("start", "reset"):
                with QSignalBlocker(self.right.controls):
                    self.right.controls.noise.setValue(-1)
            if self.free_action != "simulate" or not self.right.changed:
                self.right.set_commands(self.linked_commands(result.commands))
            self.manual.recalled = None
            self.match_reference = ((item.context["seed"], item.context["reference_count"])
                                    if self.free_action == "match" else None)
            label = f'{item.context["level"]} fit' if self.match_reference is not None else "Free model"
            self.right.camera.seed.setText(label)
            self.right.camera.display(result)
            if self.free_action == "match":
                frame_comparison(self.camera.viewer, self.right.camera.viewer)
            self.right.frame = result
            self.free_count = result.count
            # Never label an in-flight image with edits made after submission.
            parameters = (self.submitted_free[1] if self.submitted_free is not None
                          else self.right.controls.parameter_values())
            self.applied_free = (result.commands, parameters, item.context["noise_seed"],
                                 item.context["lens_directions"])
            self.manual.recorded(self.right, item, result)
            self.free_elapsed = perf_counter() - self.free_started
            if self.free_action == "start":
                self._mark_targets()
        except Exception as exc:
            error = str(exc) or repr(exc)
            if self.free_action == "start":
                self.right.frame = None
        finally:
            self.free_busy = False
            self.right.set_editable(self.right.frame is not None)
            self.right.controls.reset.setEnabled(True)
            self.fresh_button.setEnabled(True)
            self._enable()
        if self.closing:
            self.close()
            return
        if error:
            self.right.status.setText("Simulation failed. Check the inputs or reset the model.")
            QMessageBox.warning(self, "Free Control", error)
        elif self._free_inputs() != self.applied_free and not self.right.timer.isActive():
            self.manual.edited(self.right)
        else:
            self._update_free_status()

    def _commands(self):
        return self.left.commands()

    def _selection_loaded(self):
        return self.connected and (self.level.currentText(), self.seed.value()) == (
            self.frame.level, self.frame.seed)

    def _update_status(self):
        if self.busy:
            return
        self._enable()
        if not self.connected:
            return
        if not self._selection_loaded():
            self.left.timer.stop()
            self.status.setText(f"Showing {self.frame.level} / seed {self.frame.seed}. Click Load to switch.")
        elif self.session.counter is None:
            self.status.setText("Challenge count unavailable. Acquisition paused.")
        elif not self.session.counter.can_acquire:
            self.status.setText("Acquisition budget exhausted. Local simulation is still available.")
        elif self.normalised_link == self.lens_link and not self.left.timer.isActive():
            self.status.setText(f"Lenses normalised. No exposure. Still showing frame {self.frame.count}.")
        elif self._commands() != self.frame.commands:
            msg = "Auto acquisition queued" if self.left.timer.isActive() else "Click Acquire image"
            self.status.setText(f"Pending changes   ·   {msg}")
        elif self.frame.level == "L3" and self.lens_link[1] != self.frame_directions:
            self.status.setText("Lens direction changed. Click Acquire image to update the left frame.")
        elif self.showing_reference and self.frame.shot["image"].any():
            self.status.setText(f"Reference frame {self.frame.count}   /   Captured before the search")
        elif not self.frame.shot["image"].any():
            self.status.setText("No detected electrons   ·   Check the column settings.")
        else:
            self.status.setText(f"Ready   ·   Frame {self.frame.count}   ·   {self.elapsed:.2f} s")

    def _enable(self):
        for widget in (self.level, self.seed, self.seed.step_box, self.load_button):
            widget.setEnabled(not self.busy)
        self.load_button.setEnabled(not self.busy and not self.free_busy)
        self.restore_button.setEnabled(not self.busy and not self.free_busy and self.frame is not None)
        # Keep a render from picking up the previous seed's lenses while loading.
        self.right.setEnabled(not (self.busy and self.operation == "load"))
        if not self.busy or self.operation != "solve":
            self.left.set_editable((not self.busy or self.operation == "acquire") and self._selection_loaded())
        can_acquire = (not self.busy and self._selection_loaded() and self.session.counter is not None
                       and self.session.counter.can_acquire)
        self.camera.acquire.setEnabled(can_acquire)
        self.controls.lens_bar.setEnabled(not self.busy and self._selection_loaded())
        self.controls.reset.setEnabled(can_acquire and (not self.scan_plan or
                                       len(self.scan_plan.control_steps) == len(self.controls.control_fields())))
        self._links()

    def _lock_solver_inputs(self):
        """Keep the tab bars, tables and scroll areas interactive on both columns."""
        editors = [self.fresh_button]
        for panel in (self.left, self.right):
            controls, camera = panel.controls, panel.camera
            # QTableWidget may still own obsolete editors queued for deferred
            # deletion after a level switch. Only keep the current fields.
            fields = controls.step_fields().values()
            editors.extend(fields)
            editors.extend(field.step_box for field in fields)
            if controls.free:
                editors.extend(controls.lens_inputs.values())  # Linked fields have no step box.
            editors.extend(controls.findChildren(QPushButton))
            editors.extend((controls.specimen, panel.auto, camera.exposure, camera.exposure.step_box,
                            camera.binning, camera.acquire))
        # Scan locks and linked lens fields must retain their own read-only state.
        self._solver_inputs = [editor for editor in editors if editor.isEnabled()]
        for editor in self._solver_inputs:
            editor.setEnabled(False)

    def _run(self, operation, status, function, *args):
        if self.busy or self.stopped or self.closing:
            return
        self.left.timer.stop()
        self.left.changed = False
        self.operation = operation
        self.busy = True
        if operation == "solve":
            self._lock_solver_inputs()
        self._enable()
        self.status.setText(status)
        self.started = perf_counter()
        if operation in ("solve", "scan"):
            future = self.pool.submit(function, *args, on_preview=self.solver.begin_preview())
        elif operation in ("dataset", "normalise"):
            future = self.pool.submit(function, *args)
        else:
            context = self.manual.context(False, operation)
            future = self.pool.submit(capture, self.manual.store, context, self.session, function, args)
        future.add_done_callback(self.completed.emit)

    def load(self):
        if self.busy or self.free_busy:
            return
        self.right.timer.stop()
        self.manual.session_id = uuid4().hex
        self.manual.truth = None
        level = self.level.currentText()
        seed = self.seed.value()
        self.controls.clear_truth()
        self._run("load", f"Loading {level} / seed {seed} and acquiring the first image…",
                  self.session.start, seed, level)

    def restore(self):
        if self.frame is None or self.busy:
            return
        self.level.setCurrentText(self.frame.level)
        self.seed.setValue(self.frame.seed)
        self.load()

    def reset(self):
        reset = self.session.reset
        if self.lens_branch():
            reset = partial(reset, normalisation=self.lens_branch())
        self._run("reset", "Resetting controls and acquiring…", reset)

    def acquire(self):
        if not self._selection_loaded() or not self.session.counter or not self.session.counter.can_acquire:
            return
        acquire = self.session.acquire
        if self.lens_branch():
            acquire = partial(acquire, normalisation=self.lens_branch())
        self._run("acquire", f"Acquiring with {self.frame.level} / seed {self.frame.seed}…",
                  acquire, self._commands())

    def _display_frame(self, result, item=None, *, reference_directions=None):
        if self.showing_reference and reference_directions is None:
            self.camera.viewer.fit()
            self.right.camera.viewer.fit()
        self.showing_reference = reference_directions is not None
        self.elapsed = perf_counter() - self.started
        if not self.left.changed:
            self.left.set_commands(result.commands)
        self.camera.display(result)
        self.frame = self.left.frame = result
        if item is not None:
            self.frame_directions = item.context["lens_directions"]
            self.manual.recorded(self.left, item, result)
        else:
            self.frame_directions = (reference_directions.copy() if self.showing_reference
                                     else lens_directions(result.commands.lenses, self.session.lens_history))
            self.left.record = None
        self.restore_button.setToolTip(
            f"Restart {result.level} / seed {result.seed}. Reset all inputs and acquire the first image.")
        self.setWindowTitle(f"Titan 300  ·  {result.level}  ·  Seed {result.seed}")
        self.connected = True
        self.normalised_link = None
        self._sync_lenses(displayed=not self.left.changed)

    @Slot(object)
    def _finished(self, future):
        error = None
        try:
            try:
                self.solver.end_preview()
            finally:
                if self.operation == "solve":
                    for editor in self._solver_inputs:
                        editor.setEnabled(True)
                    self._solver_inputs.clear()
            item = result = None
            if self.operation == "solve":
                self.solver.finish(future)
            else:
                result = future.result()
            if self.operation == "normalise":
                self.normalised_link = self._commands().lenses, result
                result = None
                self._sync_lenses()
            elif self.operation not in ("scan", "dataset", "solve"):
                item, result = result, result.result
            if self.operation == "scan":
                self.dataset_folder = None
                self.scan_folder, result = result
                self.left.review.show()
                self.left.review.setToolTip(str(self.scan_folder))
            if self.operation == "dataset":
                self.dataset_folder, result = result, None
                self.left.review.show()
                self.left.review.setToolTip(str(self.dataset_folder))
            if self.operation == "load":
                design, result, truth = result
                self.solver.clear()
                with QSignalBlocker(self.controls):
                    self.controls.populate(design, truth)
                self.scan_plan = self.scan_folder = None
                self.dataset_folder = None
                self.scan_tab = 0
                self.controls.set_scan_locks(None)
                self.left.review.hide()
                self._scan_label()
            if result is not None:
                self._display_frame(result, item)
            if self.operation == "load":
                self._mark_targets()
        except Exception as exc:
            error = str(exc) or repr(exc)
            if self.operation == "load":
                self.connected = False
        finally:
            self.busy = False
            if self.operation in ("scan", "dataset"):
                self._scan_label()
            self._enable()
        if self.closing:
            self.close()
            return
        if error:
            self.status.setText("Request failed. " + ("Reload a seed to continue." if not self.connected
                                                     else "Showing the last successful frame."))
            QMessageBox.warning(self, "Titan request failed", error)
        else:
            self._update_status()
            if self.operation == "load" and self.right.frame is None:
                self.start_free()
            else:
                self._update_free_status()
            if self.operation == "scan":
                self.review_scan()
            elif self.operation == "dataset":
                action = "Stopped" if self.scan_stop.is_set() else "Saved"
                self.status.setText(f"{action} local pairs. Click Review to inspect.")

    def shutdown(self):
        if not self.stopped:
            self.solver.cancel()
            self.stopped = True
            self.pool.submit(self.session.close)
            self.pool.submit(self.model.close)
            self.pool.shutdown(wait=True)

    def closeEvent(self, event):
        self.left.timer.stop()
        self.right.timer.stop()
        if self.busy or self.free_busy:
            self.scan_stop.set()
            self.solver.cancel()
            self.closing = True
            self.status.setText("Finishing the current request before closing…")
            event.ignore()
            return
        if self.manual.retry and QMessageBox.question(
                self, "Unsaved images", "Close and discard unsaved images? Choose No to retry in another folder.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            self.closing = False
            self._enable()
            event.ignore()
            return
        self.shutdown()
        event.accept()


def create_app():
    QLocale.setDefault(QLocale.c())
    app = QApplication(sys.argv)
    app.setApplicationName("Titan 300")
    app.setStyle("Fusion")
    QDir.addSearchPath("titan", str(ASSETS))
    app.setStyleSheet((ASSETS / "style.qss").read_text(encoding="utf-8"))
    return app


def main():
    app = create_app()
    window = Window(prompt_scan="--scan-setup" in sys.argv)
    screen = app.primaryScreen().availableGeometry()
    window.resize(min(1690, int(screen.width() * 0.97)), min(1060, int(screen.height() * 0.94)))
    if screen.width() < 1440 or screen.height() < 885:
        window.showMaximized()
    else:
        window.show()
    try:
        return app.exec()
    finally:
        window.shutdown()


if __name__ == "__main__":
    sys.exit(main())
