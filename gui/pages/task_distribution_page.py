"""Dedicated Task Distribution view based on raw monitor_records."""
from PySide6.QtWidgets import QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget


class TaskDistributionPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        title = QLabel("Task Distribution")
        title.setStyleSheet("font-size: 18px; font-weight: bold;")
        layout.addWidget(title)
        layout.addWidget(QLabel("Tasks are grouped by the worker that actually executed them."))
        self.worker_table = QTableWidget(0, 5)
        self.worker_table.setHorizontalHeaderLabels(["Worker", "Tasks", "Completed", "Failed", "Load"])
        self.worker_table.setSortingEnabled(True)
        layout.addWidget(self.worker_table)
        self.task_table = QTableWidget(0, 8)
        self.task_table.setHorizontalHeaderLabels(
            ["Task", "Worker", "Name", "Round", "Duration (s)", "Status", "Chunk", "Cost"])
        self.task_table.setSortingEnabled(True)
        layout.addWidget(self.task_table, 1)

    def update_from_result(self, row):
        raw = row.get("raw", {}) or {}
        records = raw.get("monitor_records", []) or []
        workers = {}
        for rec in records:
            wid = rec.get("worker", "-")
            item = workers.setdefault(wid, {"tasks": 0, "completed": 0, "failed": 0, "load": 0.0})
            item["tasks"] += 1
            item["completed"] += int(bool(rec.get("ok", False)))
            item["failed"] += int(not rec.get("ok", False))
            item["load"] += float(rec.get("cost", 0) or 0)
        self.worker_table.setSortingEnabled(False)
        self.worker_table.setRowCount(len(workers))
        for r, (wid, stats) in enumerate(sorted(workers.items(), key=lambda x: str(x[0]))):
            values = [wid, stats["tasks"], stats["completed"], stats["failed"], f'{stats["load"]:.3f}']
            for c, value in enumerate(values):
                self.worker_table.setItem(r, c, QTableWidgetItem(str(value)))
        self.worker_table.setSortingEnabled(True)
        self.task_table.setSortingEnabled(False)
        self.task_table.setRowCount(len(records))
        for r, rec in enumerate(records):
            duration = rec.get("duration")
            if duration is None and rec.get("start") is not None and rec.get("end") is not None:
                duration = rec["end"] - rec["start"]
            values = [rec.get("task", "-"), rec.get("worker", "-"), rec.get("name", "-"),
                      rec.get("round", "-"), f"{float(duration or 0):.4f}",
                      "Completed" if rec.get("ok", False) else "Failed",
                      rec.get("chunk", "-"), f'{float(rec.get("cost", 0) or 0):.3f}']
            for c, value in enumerate(values):
                self.task_table.setItem(r, c, QTableWidgetItem(str(value)))
        self.task_table.setSortingEnabled(True)
