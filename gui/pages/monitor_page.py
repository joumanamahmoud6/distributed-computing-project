"""Screen 2: Live Monitor."""

import time
import psutil
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QFormLayout,
    QGroupBox,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


class MonitorPage(QWidget):
    """Displays live experiment progress, system metrics, and worker/fault events."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._start_time = None
        self._timer = QTimer(self)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._poll_system_metrics)
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(12)

        title = QLabel("Live Monitor")
        title.setStyleSheet("font-size: 18px; font-weight: bold;")
        root.addWidget(title)

        info_group = QGroupBox("Current Execution")
        form = QFormLayout(info_group)
        self.mode_label = QLabel("-")
        self.algo_label = QLabel("-")
        self.sched_label = QLabel("-")
        self.lb_label = QLabel("-")
        self.elapsed_label = QLabel("0.00 s")
        self.workers_label = QLabel("-")
        self.tasks_label = QLabel("0 completed / 0 failed")
        self.retries_label = QLabel("0")
        self.cpu_label = QLabel("-")
        self.ram_label = QLabel("-")

        form.addRow("Execution mode:", self.mode_label)
        form.addRow("Algorithm:", self.algo_label)
        form.addRow("Scheduling:", self.sched_label)
        form.addRow("Load balancing:", self.lb_label)
        form.addRow("Elapsed time:", self.elapsed_label)
        form.addRow("Active workers:", self.workers_label)
        form.addRow("Tasks:", self.tasks_label)
        form.addRow("Retried tasks:", self.retries_label)
        form.addRow("CPU usage:", self.cpu_label)
        form.addRow("RAM usage:", self.ram_label)
        root.addWidget(info_group)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        root.addWidget(self.progress_bar)

        root.addWidget(QLabel("Detailed Worker Status:"))
        self.worker_table = QTableWidget(0, 9)
        self.worker_table.setHorizontalHeaderLabels(
            ["Worker", "PID / Address", "State", "Current task", "Completed",
             "Failed", "Retried", "Busy (s)", "Utilization"])
        root.addWidget(self.worker_table)

        root.addWidget(QLabel("Events & Fault-Tolerance Log:"))
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        root.addWidget(self.log_box, 1)

    def reset_for_run(self, cfg):
        self.mode_label.setText(cfg.get("mode", "-"))
        self.algo_label.setText(cfg.get("algorithm", "-"))
        self.sched_label.setText(cfg.get("scheduling", "-"))
        self.lb_label.setText(str(cfg.get("load_balancing", False)))
        self.elapsed_label.setText("0.00 s")
        self.workers_label.setText(str(cfg.get("n_workers", "-")))
        self.tasks_label.setText("0 completed / 0 failed")
        self.retries_label.setText("0")
        self.cpu_label.setText("-")
        self.ram_label.setText("-")
        self.progress_bar.setValue(0)
        self.log_box.clear()
        self.append_event(f"Started {cfg.get('algorithm')} in {cfg.get('mode')} mode...")
        self._start_time = time.perf_counter()
        psutil.cpu_percent(interval=None)
        self._timer.start()

    def _poll_system_metrics(self):
        if self._start_time is not None:
            self.elapsed_label.setText(f"{time.perf_counter() - self._start_time:.2f} s")
        self.cpu_label.setText(f"{psutil.cpu_percent(interval=None):.1f} %")
        ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        self.ram_label.setText(f"{ram_mb:.1f} MB")

    def stop_live_timer(self):
        self._timer.stop()

    def update_progress(self, done, total, rnd=None):
        if total and total > 0:
            pct = int(min(100, (done / total) * 100))
            self.progress_bar.setValue(pct)
        self.tasks_label.setText(f"{done} / {total} tasks (round {rnd})" if rnd is not None else f"{done} / {total} tasks")

    def update_from_result(self, row):
        self.stop_live_timer()
        self.elapsed_label.setText(f"{row.get('time', 0.0):.3f} s")
        self.workers_label.setText(f"{row.get('workers_active', row.get('workers', '-'))}")
        self.tasks_label.setText(
            f"{row.get('tasks_completed', 0)} completed / {row.get('tasks_failed', 0)} failed"
        )
        self.retries_label.setText(str(row.get("rescheduled", row.get("rescheduled_tasks", 0)) or 0))
        avg_cpu = row.get("avg_cpu")
        peak_ram = row.get("peak_ram_mb")
        self.cpu_label.setText(f"{avg_cpu:.1f} %" if avg_cpu is not None else "N/A")
        self.ram_label.setText(f"{peak_ram:.1f} MB" if peak_ram is not None else "N/A")
        self.progress_bar.setValue(100)
        report = (row.get("raw", {}) or {}).get("worker_report", []) or []
        records = (row.get("raw", {}) or {}).get("monitor_records", []) or []
        self.worker_table.setRowCount(len(report))
        retries = row.get("rescheduled", row.get("rescheduled_tasks", 0)) or 0
        for r, worker in enumerate(report):
            mine = [x for x in records if x.get("worker") == worker.get("worker")]
            current = mine[-1].get("name", "-") if mine else "-"
            values = [worker.get("worker", "-"), worker.get("pid", "-"), worker.get("state", "-"),
                      current, worker.get("tasks", 0), worker.get("failed", 0), retries,
                      f'{float(worker.get("busy", 0) or 0):.3f}',
                      f'{100 * float(worker.get("utilization", 0) or 0):.1f}%']
            for c, value in enumerate(values):
                self.worker_table.setItem(r, c, QTableWidgetItem(str(value)))

    def append_event(self, text):
        self.log_box.appendPlainText(text)
