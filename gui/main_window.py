"""Main window with sidebar navigation and background worker lifecycle."""

from PySide6.QtCore import QThread
from PySide6.QtWidgets import (
    QHBoxLayout,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QStackedWidget,
    QWidget,
)

from gui.pages.configure_page import ConfigurePage
from gui.pages.dashboard_page import DashboardPage
from gui.pages.monitor_page import MonitorPage
from gui.pages.results_page import ResultsPage
from gui.pages.task_distribution_page import TaskDistributionPage
from gui.workers.experiment_worker import ExperimentWorker


class MainWindow(QMainWindow):
    """Top-level PySide6 window for the Distributed Processing application."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Distributed Processing — Experiment Dashboard")
        self.resize(1100, 750)

        self._thread = None
        self._worker = None

        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)

        self.nav = QListWidget()
        self.nav.setFixedWidth(180)
        self.nav.addItems(["Dashboard", "Configure & Run", "Live Monitor", "Results", "Task Distribution"])
        self.nav.setCurrentRow(0)
        layout.addWidget(self.nav)

        self.stack = QStackedWidget()
        self.dashboard_page = DashboardPage()
        self.configure_page = ConfigurePage()
        self.monitor_page = MonitorPage()
        self.results_page = ResultsPage()
        self.task_distribution_page = TaskDistributionPage()

        self.stack.addWidget(self.dashboard_page)
        self.stack.addWidget(self.configure_page)
        self.stack.addWidget(self.monitor_page)
        self.stack.addWidget(self.results_page)
        self.stack.addWidget(self.task_distribution_page)
        layout.addWidget(self.stack, 1)

        self.nav.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.configure_page.start_requested.connect(self._start_experiment)
        self.configure_page.stop_requested.connect(self._stop_experiment)
        self.dashboard_page.algorithm_selected.connect(self.configure_page.algo_combo.setCurrentText)

    def _start_experiment(self, config, preloaded_data):
        if self._thread is not None and self._thread.isRunning():
            return

        self.configure_page.set_running(True, "Running...")
        self.monitor_page.reset_for_run(config)
        self.nav.setCurrentRow(2)  # Switch to Live Monitor

        self._thread = QThread(self)
        self._worker = ExperimentWorker(config, preloaded_data=preloaded_data)
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.progress_updated.connect(self.monitor_page.update_progress)
        self._worker.event_logged.connect(self.monitor_page.append_event)
        self._worker.run_completed.connect(self._on_run_completed)
        self._worker.run_failed.connect(self._on_run_failed)

        self._worker.run_completed.connect(self._thread.quit)
        self._worker.run_failed.connect(self._thread.quit)
        self._thread.finished.connect(self._cleanup_worker)

        self._thread.start()

    def _stop_experiment(self):
        if self._worker is not None:
            self._worker.request_stop()
            self.configure_page.set_running(True, "Stopping after current run...")
            self.monitor_page.append_event("Stop requested; active execution will stop at the next safe task/iteration boundary.")

    def _on_run_completed(self, rows):
        self.monitor_page.stop_live_timer()
        self.configure_page.set_running(False, "Completed")
        if rows:
            self.monitor_page.update_from_result(rows[-1])
            self.results_page.add_results(rows)
            self.dashboard_page.add_results(rows)
            self.task_distribution_page.update_from_result(rows[-1])

    def _on_run_failed(self, error_text):
        self.monitor_page.stop_live_timer()
        self.configure_page.set_running(False, "Failed")
        self.monitor_page.append_event(f"ERROR:\n{error_text}")
        QMessageBox.critical(self, "Experiment Failed", error_text[:1000])

    def _cleanup_worker(self):
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None
        if self._thread is not None:
            self._thread.deleteLater()
            self._thread = None

    def closeEvent(self, event):
        if self._thread is not None and self._thread.isRunning():
            QMessageBox.warning(
                self,
                "Experiment Running",
                "An experiment is currently running in the background. "
                "Please wait for it to finish before closing.",
            )
            event.ignore()
            return
        event.accept()
