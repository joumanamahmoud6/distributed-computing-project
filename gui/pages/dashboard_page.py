"""Screen 1: dashboard and algorithm overview required by the project brief."""
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QFormLayout, QLabel, QVBoxLayout, QWidget

from gui.integration.engine_adapter import get_supported_algorithms, get_supported_modes, machine_info


class DashboardPage(QWidget):
    algorithm_selected = Signal(str)

    DESCRIPTIONS = {
        "kmeans": "Large-scale numerical clustering using iterative K-Means.",
        "graph": "CSR graph processing with BFS, PageRank, and degree centrality.",
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self._recent = []
        root = QVBoxLayout(self)
        title = QLabel("Distributed Processing Dashboard")
        title.setStyleSheet("font-size: 20px; font-weight: bold;")
        root.addWidget(title)
        root.addWidget(QLabel("Select an algorithm below, then configure and run an experiment."))

        form = QFormLayout()
        self.algorithm_combo = QComboBox()
        self.algorithm_combo.addItems(list(get_supported_algorithms()))
        self.algorithm_combo.currentTextChanged.connect(self._on_algorithm_changed)
        form.addRow("Algorithm:", self.algorithm_combo)
        self.description_label = QLabel()
        self.description_label.setWordWrap(True)
        form.addRow("Description:", self.description_label)
        form.addRow("Execution modes:", QLabel(", ".join(get_supported_modes())))
        info = machine_info()
        form.addRow("CPU cores:", QLabel(str(info.get("logical_cores", "N/A"))))
        form.addRow("System memory:", QLabel(f"{info.get('ram_gb', 'N/A')} GB"))
        root.addLayout(form)
        root.addWidget(QLabel("Recent experiments"))
        self.recent_label = QLabel("No experiments completed yet.")
        self.recent_label.setWordWrap(True)
        root.addWidget(self.recent_label)
        root.addStretch()
        self._on_algorithm_changed(self.algorithm_combo.currentText())

    def _on_algorithm_changed(self, algorithm):
        self.description_label.setText(self.DESCRIPTIONS.get(algorithm, ""))
        self.algorithm_selected.emit(algorithm)

    def add_results(self, rows):
        self._recent.extend(rows)
        lines = []
        for row in self._recent[-5:]:
            lines.append(f"{row.get('algorithm')} / {row.get('mode')} / {row.get('size')} items / {row.get('time', 0):.3f}s")
        self.recent_label.setText("\n".join(lines) if lines else "No experiments completed yet.")
