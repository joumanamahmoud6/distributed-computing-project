"""Screen 3: Results & Charts."""

import csv
import datetime
import os
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from gui.integration.engine_adapter import add_speedup, save_rows
from gui.widgets.chart_widgets import ChartCanvasWidget, build_chart_figure


class ResultsPage(QWidget):
    """Displays experiment history table, the 4 required charts, and CSV export."""

    CHART_OPTIONS = [
        ("Execution Time Comparison", "execution_time"),
        ("Speedup & Efficiency", "speedup_efficiency"),
        ("Chunk Size Effect", "chunk_size"),
        ("Worker Timeline", "worker_timeline"),
        ("Scalability", "scalability"),
        ("Worker Utilization", "worker_utilization"),
        ("Memory Consumption", "memory"),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rows = []
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("Results & Charts")
        title.setStyleSheet("font-size: 18px; font-weight: bold;")
        header.addWidget(title)
        header.addStretch()

        self.load_btn = QPushButton("Load CSV...")
        self.load_btn.clicked.connect(self._on_load_csv)
        header.addWidget(self.load_btn)

        self.export_btn = QPushButton("Export CSV")
        self.export_btn.clicked.connect(self._on_export_csv)
        header.addWidget(self.export_btn)
        self.export_pdf_btn = QPushButton("Export PDF Report")
        self.export_pdf_btn.clicked.connect(self._on_export_pdf)
        header.addWidget(self.export_pdf_btn)
        root.addLayout(header)

        filter_bar = QHBoxLayout()
        filter_bar.addWidget(QLabel("Filter algorithm:"))
        self.algo_filter = QComboBox()
        self.algo_filter.addItems(["All", "kmeans", "graph"])
        self.algo_filter.currentTextChanged.connect(self._on_filter_changed)
        filter_bar.addWidget(self.algo_filter)

        self.compare_sel_btn = QPushButton("Chart Selected Rows")
        self.compare_sel_btn.clicked.connect(self._refresh_chart)
        filter_bar.addWidget(self.compare_sel_btn)

        self.clear_sel_btn = QPushButton("Show All in Chart")
        self.clear_sel_btn.clicked.connect(self._on_clear_selection)
        filter_bar.addWidget(self.clear_sel_btn)
        filter_bar.addStretch()
        root.addLayout(filter_bar)

        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels([
            "Algorithm", "Mode", "Size", "Workers", "Chunk",
            "Scheduling", "Load Bal.", "Time (s)", "Speedup"
        ])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        self.table.horizontalHeader().setStretchLastSection(True)
        root.addWidget(self.table, 1)

        self.details_label = QLabel("Select a row to inspect run details, or select multiple rows to compare in charts.")
        self.details_label.setWordWrap(True)
        self.details_label.setStyleSheet("color: #444; padding: 4px;")
        root.addWidget(self.details_label)

        chart_bar = QHBoxLayout()
        chart_bar.addWidget(QLabel("Chart:"))
        self.chart_combo = QComboBox()
        for label, _ in self.CHART_OPTIONS:
            self.chart_combo.addItem(label)
        self.chart_combo.currentIndexChanged.connect(self._refresh_chart)
        chart_bar.addWidget(self.chart_combo)
        chart_bar.addStretch()
        root.addLayout(chart_bar)

        self.chart_widget = ChartCanvasWidget()
        root.addWidget(self.chart_widget, 2)

    def add_results(self, new_rows):
        self._rows.extend(new_rows)
        add_speedup(self._rows)
        self._display_rows = list(self._rows)
        self._refresh_table()
        self._refresh_chart()

    def _visible_rows(self):
        rows = getattr(self, "_display_rows", self._rows)
        flt = self.algo_filter.currentText() if hasattr(self, "algo_filter") else "All"
        if flt != "All":
            rows = [r for r in rows if str(r.get("algorithm", "")).startswith(flt)]
        return rows

    def _refresh_table(self):
        rows = self._visible_rows()
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            vals = [
                str(r.get("algorithm", "")),
                str(r.get("mode", "")),
                str(r.get("size", "")),
                str(r.get("workers", "")),
                str(r.get("chunk_size", "-")),
                str(r.get("scheduling", "")),
                str(r.get("load_balancing", "")),
                f"{r['time']:.4f}" if isinstance(r.get("time"), (int, float)) else "-",
                f"{r['speedup']:.4g}" if isinstance(r.get("speedup"), (int, float)) else "-",
            ]
            for j, v in enumerate(vals):
                self.table.setItem(i, j, QTableWidgetItem(v))

    def _on_selection_changed(self):
        selected_indices = sorted({idx.row() for idx in self.table.selectedIndexes()})
        rows = self._visible_rows()
        if not selected_indices:
            self.details_label.setText("Select a row to inspect run details, or select multiple rows to compare in charts.")
            return
        r = rows[selected_indices[-1]]
        self.details_label.setText(
            f"Selected ({len(selected_indices)}): {r.get('algorithm')} | mode={r.get('mode')} | "
            f"time={r.get('time')}s | tasks={r.get('tasks_completed', '-')} | "
            f"cpu={r.get('avg_cpu', '-')}% | ram={r.get('peak_ram_mb', '-')} MB | "
            f"failures={r.get('worker_failures', 0)}"
        )

    def _on_filter_changed(self, *_):
        self.table.clearSelection()
        self._refresh_table()
        self._refresh_chart()

    def _on_clear_selection(self):
        self.table.clearSelection()
        self._refresh_chart()

    def _refresh_chart(self):
        idx = self.chart_combo.currentIndex()
        _, kind = self.CHART_OPTIONS[idx]
        visible = self._visible_rows()
        selected_indices = sorted({i.row() for i in self.table.selectedIndexes()})
        target_rows = [visible[i] for i in selected_indices if not visible[i].get("is_summary")] if selected_indices else [r for r in visible if not r.get("is_summary")]
        if not target_rows:
            target_rows = [r for r in visible if not r.get("is_summary")]
        fig, msg = build_chart_figure(kind, target_rows)
        if fig is not None:
            self.chart_widget.set_figure(fig)
        else:
            self.chart_widget.show_message(msg or "Data not available from the current engine.")

    def _on_load_csv(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load Results CSV", "results", "CSV Files (*.csv)")
        if not path or not os.path.exists(path):
            return
        loaded = []
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                for num_k in ("size", "workers", "chunk_size", "tasks_completed", "tasks_failed", "worker_failures"):
                    if row.get(num_k) not in (None, "", "None"):
                        try:
                            row[num_k] = int(float(row[num_k]))
                        except ValueError:
                            pass
                for flt_k in ("time", "speedup", "efficiency", "avg_cpu", "peak_ram_mb"):
                    if row.get(flt_k) not in (None, "", "None"):
                        try:
                            row[flt_k] = float(row[flt_k])
                        except ValueError:
                            pass
                loaded.append(row)
        if loaded:
            self.add_results(loaded)

    def _on_export_csv(self):
        if not self._rows:
            QMessageBox.information(self, "Export CSV", "No experiment results to export yet.")
            return
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = save_rows(self._rows, f"gui_results_{ts}.csv")
        QMessageBox.information(self, "Export CSV", f"Saved results to:\n{path}")

    def _on_export_pdf(self):
        if not self._rows:
            QMessageBox.information(self, "Export PDF Report", "No experiment results to export yet.")
            return
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs("results", exist_ok=True)
        path = os.path.join("results", f"gui_report_{ts}.pdf")
        with PdfPages(path) as pdf:
            title = Figure(figsize=(11, 8.5))
            ax = title.subplots()
            ax.axis("off")
            lines = ["Distributed Processing Performance Report", "",
                     f"Experiments: {len(self._rows)}"]
            for row in self._rows[-10:]:
                lines.append(f"{row.get('algorithm')} | {row.get('mode')} | "
                             f"size={row.get('size')} | time={row.get('time', 0):.4f}s")
            ax.text(0.05, 0.95, "\n".join(lines), va="top", family="monospace", fontsize=12)
            pdf.savefig(title, bbox_inches="tight")
            for _, kind in self.CHART_OPTIONS:
                fig, _ = build_chart_figure(kind, self._rows)
                if fig is not None:
                    pdf.savefig(fig, bbox_inches="tight")
        QMessageBox.information(self, "Export PDF Report", f"Saved report to:\n{path}")
