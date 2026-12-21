"""Screen 1: Configure & Run."""

import os
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from gui.integration.engine_adapter import (
    generate_or_load_dataset,
    get_data_sources,
    get_supported_algorithms,
    get_supported_modes,
    get_supported_scheduling,
    load_dataset_file,
)


class ConfigurePage(QWidget):
    """Configuration form, validation, dataset preview, and Start/Stop controls."""

    start_requested = Signal(dict, object)  # config dict, optional preloaded_data
    stop_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._preloaded_data = None
        self._build_ui()
        self._update_summary()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(12)

        title = QLabel("Configure & Run Experiment")
        title.setStyleSheet("font-size: 18px; font-weight: bold;")
        root.addWidget(title)

        note = QLabel(
            "Supported algorithms from execution/runner.py: kmeans, graph. "
            "(Note: Monte Carlo is not yet implemented in the existing engine.)"
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #555;")
        root.addWidget(note)

        # --- Algorithm & Dataset ---
        algo_group = QGroupBox("Algorithm & Dataset")
        algo_form = QFormLayout(algo_group)

        self.algo_combo = QComboBox()
        self.algo_combo.addItems(list(get_supported_algorithms()))
        self.algo_combo.currentTextChanged.connect(self._on_algo_changed)
        algo_form.addRow("Algorithm:", self.algo_combo)

        self.data_source_combo = QComboBox()
        self.data_source_combo.addItems(list(get_data_sources()))
        algo_form.addRow("Data source:", self.data_source_combo)

        self.size_spin = QSpinBox()
        self.size_spin.setRange(100, 10_000_000)
        self.size_spin.setSingleStep(10_000)
        self.size_spin.setValue(100_000)
        algo_form.addRow("Size (points / nodes):", self.size_spin)

        self.k_spin = QSpinBox()
        self.k_spin.setRange(2, 100)
        self.k_spin.setValue(5)
        algo_form.addRow("K (K-Means clusters):", self.k_spin)

        self.n_clusters_spin = QSpinBox()
        self.n_clusters_spin.setRange(1, 50)
        self.n_clusters_spin.setValue(3)
        algo_form.addRow("Data clusters (K-Means):", self.n_clusters_spin)

        self.n_features_spin = QSpinBox()
        self.n_features_spin.setRange(1, 100)
        self.n_features_spin.setValue(2)
        algo_form.addRow("Features (K-Means):", self.n_features_spin)

        self.skewed_check = QCheckBox("Skewed clusters (K-Means)")
        algo_form.addRow("", self.skewed_check)

        self.avg_degree_spin = QSpinBox()
        self.avg_degree_spin.setRange(1, 200)
        self.avg_degree_spin.setValue(10)
        algo_form.addRow("Avg degree (Graph):", self.avg_degree_spin)

        self.powerlaw_check = QCheckBox("Power-law graph (Graph)")
        self.powerlaw_check.setChecked(True)
        algo_form.addRow("", self.powerlaw_check)

        self.save_data_check = QCheckBox("Save generated dataset to datasets/")
        algo_form.addRow("", self.save_data_check)

        data_btn_row = QHBoxLayout()
        self.prep_data_btn = QPushButton("Generate / Load Dataset")
        self.prep_data_btn.clicked.connect(self._on_prepare_dataset)
        self.data_status_label = QLabel("Dataset: will be loaded/generated on Start")
        data_btn_row.addWidget(self.prep_data_btn)
        self.upload_data_btn = QPushButton("Upload Dataset...")
        self.upload_data_btn.clicked.connect(self._on_upload_dataset)
        data_btn_row.addWidget(self.upload_data_btn)
        data_btn_row.addWidget(self.data_status_label, 1)
        algo_form.addRow(data_btn_row)

        root.addWidget(algo_group)

        # --- Execution, Scheduling & Fault Tolerance ---
        exec_group = QGroupBox("Execution, Scheduling & Fault Tolerance")
        exec_form = QFormLayout(exec_group)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(list(get_supported_modes()))
        self.mode_combo.setCurrentText("distributed")
        self.mode_combo.currentTextChanged.connect(self._update_summary)
        exec_form.addRow("Execution mode:", self.mode_combo)

        self.workers_spin = QSpinBox()
        self.workers_spin.setRange(1, max(1, (os.cpu_count() or 4) * 2))
        self.workers_spin.setValue(min(4, os.cpu_count() or 1))
        exec_form.addRow("Workers:", self.workers_spin)

        self.dask_threads_spin = QSpinBox()
        self.dask_threads_spin.setRange(1, max(1, os.cpu_count() or 1))
        self.dask_threads_spin.setValue(1)
        self.dask_threads_spin.setToolTip("Dask threads allocated to each worker")
        exec_form.addRow("Dask threads / worker:", self.dask_threads_spin)

        self.chunk_spin = QSpinBox()
        self.chunk_spin.setRange(10, 1_000_000)
        self.chunk_spin.setSingleStep(1_000)
        self.chunk_spin.setValue(10_000)
        exec_form.addRow("Chunk size:", self.chunk_spin)

        self.sched_combo = QComboBox()
        self.sched_combo.addItems(list(get_supported_scheduling()))
        self.sched_combo.setCurrentText("dynamic")
        exec_form.addRow("Scheduling:", self.sched_combo)

        self.lb_check = QCheckBox("Enable load balancing")
        exec_form.addRow("", self.lb_check)

        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 999_999)
        self.seed_spin.setValue(42)
        exec_form.addRow("Random seed:", self.seed_spin)

        self.reps_spin = QSpinBox()
        self.reps_spin.setRange(1, 20)
        self.reps_spin.setValue(1)
        exec_form.addRow("Repetitions:", self.reps_spin)

        self.fault_check = QCheckBox("Fault Tolerance Test (kill a worker in distributed mode)")
        exec_form.addRow("", self.fault_check)

        ft_row = QHBoxLayout()
        self.kill_worker_spin = QSpinBox()
        self.kill_worker_spin.setRange(0, 32)
        self.kill_worker_spin.setValue(1)
        self.kill_after_spin = QSpinBox()
        self.kill_after_spin.setRange(1, 1000)
        self.kill_after_spin.setValue(4)
        ft_row.addWidget(QLabel("Kill worker:"))
        ft_row.addWidget(self.kill_worker_spin)
        ft_row.addWidget(QLabel("after tasks:"))
        ft_row.addWidget(self.kill_after_spin)
        exec_form.addRow("Fault plan:", ft_row)

        root.addWidget(exec_group)

        # --- Summary & Controls ---
        self.summary_label = QLabel()
        self.summary_label.setWordWrap(True)
        root.addWidget(self.summary_label)

        self.status_label = QLabel("Status: Idle")
        self.status_label.setStyleSheet("font-weight: bold;")
        root.addWidget(self.status_label)

        btn_row = QHBoxLayout()
        self.start_btn = QPushButton("Start Experiment")
        self.start_btn.setStyleSheet("padding: 8px 16px; font-weight: bold;")
        self.start_btn.clicked.connect(self._on_start)

        self.stop_btn = QPushButton("Stop Experiment")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_requested.emit)

        self.matrix_btn = QPushButton("Run Comparison Workflow")
        self.matrix_btn.setToolTip("Run the configured dataset through sequential, multicore and distributed modes with 1 and N workers.")
        self.matrix_btn.clicked.connect(self._on_matrix_start)

        btn_row.addWidget(self.start_btn)
        btn_row.addWidget(self.matrix_btn)
        btn_row.addWidget(self.stop_btn)
        btn_row.addStretch()
        root.addLayout(btn_row)
        root.addStretch()

        for w in (self.algo_combo, self.mode_combo, self.size_spin, self.workers_spin,
                  self.chunk_spin, self.sched_combo, self.lb_check, self.reps_spin,
                  self.fault_check):
            if hasattr(w, "currentTextChanged"):
                w.currentTextChanged.connect(self._update_summary)
            elif hasattr(w, "valueChanged"):
                w.valueChanged.connect(self._update_summary)
            elif hasattr(w, "stateChanged"):
                w.stateChanged.connect(self._update_summary)

        self._on_algo_changed(self.algo_combo.currentText())

    def _on_algo_changed(self, algo):
        is_km = (algo == "kmeans")
        self.k_spin.setEnabled(is_km)
        self.n_clusters_spin.setEnabled(is_km)
        self.n_features_spin.setEnabled(is_km)
        self.skewed_check.setEnabled(is_km)
        self.avg_degree_spin.setEnabled(not is_km)
        self.powerlaw_check.setEnabled(not is_km)
        self._preloaded_data = None
        self.data_status_label.setText("Dataset: will be loaded/generated on Start")
        self._update_summary()

    def get_config(self):
        return {
            "algorithm": self.algo_combo.currentText(),
            "data_source": self.data_source_combo.currentText(),
            "size": self.size_spin.value(),
            "k": self.k_spin.value(),
            "n_clusters": self.n_clusters_spin.value(),
            "n_features": self.n_features_spin.value(),
            "skewed": self.skewed_check.isChecked(),
            "avg_degree": self.avg_degree_spin.value(),
            "powerlaw": self.powerlaw_check.isChecked(),
            "save_data": self.save_data_check.isChecked(),
            "mode": self.mode_combo.currentText(),
            "n_workers": self.workers_spin.value(),
            "threads_per_worker": self.dask_threads_spin.value(),
            "dask_processes": False,
            "dask_max_retries": 2,
            "chunk_size": self.chunk_spin.value(),
            "scheduling": self.sched_combo.currentText(),
            "load_balancing": self.lb_check.isChecked(),
            "seed": self.seed_spin.value(),
            "repetitions": self.reps_spin.value(),
            "fault_test": self.fault_check.isChecked(),
            "kill_worker": self.kill_worker_spin.value(),
            "kill_after": self.kill_after_spin.value(),
        }

    def _update_summary(self):
        cfg = self.get_config()
        ft = " | Fault Test ON" if (cfg["mode"] in ("distributed", "dask") and cfg["fault_test"]) else ""
        self.summary_label.setText(
            f"Summary: {cfg['algorithm']} | mode={cfg['mode']} | size={cfg['size']:,} | "
            f"workers={cfg['n_workers']} | chunk={cfg['chunk_size']:,} | "
            f"scheduling={cfg['scheduling']} | load_balancing={cfg['load_balancing']} | "
            f"dask_threads={cfg['threads_per_worker']} | "
            f"reps={cfg['repetitions']}{ft}"
        )

    def _on_prepare_dataset(self):
        cfg = self.get_config()
        try:
            self.data_status_label.setText("Preparing dataset...")
            data, msg = generate_or_load_dataset(cfg)
            self._preloaded_data = data
            self.data_status_label.setText(msg)
        except Exception as exc:
            self._preloaded_data = None
            self.data_status_label.setText(f"Dataset error: {exc}")

    def _on_upload_dataset(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Upload Dataset", "", "Datasets (*.npy *.npz *.csv);;All files (*)")
        if not path:
            return
        try:
            self._preloaded_data, msg = load_dataset_file(path, self.get_config())
            self.data_status_label.setText(msg)
        except Exception as exc:
            self._preloaded_data = None
            self.data_status_label.setText(f"Upload error: {exc}")

    def _on_start(self):
        cfg = self.get_config()
        self.start_requested.emit(cfg, self._preloaded_data)

    def _on_matrix_start(self):
        cfg = self.get_config()
        cfg["experiment_matrix"] = True
        cfg["matrix_modes"] = ["sequential", "multicore", "distributed"]
        cfg["matrix_workers"] = [1, cfg["n_workers"]]
        cfg["matrix_sizes"] = [cfg["size"], min(10_000_000, cfg["size"] * 2)]
        cfg["matrix_densities"] = [cfg["avg_degree"], min(200, cfg["avg_degree"] * 2)]
        self.start_requested.emit(cfg, self._preloaded_data)

    def set_running(self, running, status_text):
        self.start_btn.setEnabled(not running)
        self.matrix_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.status_label.setText(f"Status: {status_text}")
