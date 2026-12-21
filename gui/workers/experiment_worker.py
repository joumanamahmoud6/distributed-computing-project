"""Background QThread worker for running experiments without freezing the GUI."""

import time
import traceback
import threading
from copy import deepcopy
from PySide6.QtCore import QObject, Signal, Slot

from gui.integration.engine_adapter import (
    add_speedup,
    execute_experiment,
    generate_or_load_dataset,
)


class ExperimentWorker(QObject):
    """Runs one or more repetitions of an experiment in a background QThread.

    MONITORING CONNECTION:
    Engine callbacks (`event_callback`, `progress_callback`) are forwarded to
    Qt signals so that all widget updates happen safely on the main GUI thread.
    """

    started_run = Signal(dict)          # Emitted when a run starts (config)
    progress_updated = Signal(int, int, object)  # done, total, round_id
    event_logged = Signal(str)          # Human-readable event / status line
    run_completed = Signal(list)        # List of result row dicts
    run_failed = Signal(str)            # Error message with traceback

    def __init__(self, config, preloaded_data=None):
        super().__init__()
        self.config = dict(config)
        self.preloaded_data = preloaded_data
        self._stop_event = threading.Event()

    def request_stop(self):
        """Request cooperative cancellation of the active backend and workflow."""
        self._stop_event.set()

    def _configs_to_run(self):
        if not self.config.get("experiment_matrix"):
            return [self.config]
        modes = list(self.config.get("matrix_modes") or ["sequential", "multicore", "distributed"])
        workers = list(self.config.get("matrix_workers") or [1, self.config.get("n_workers", 4)])
        sizes = list(self.config.get("matrix_sizes") or [self.config.get("size", 100000)])
        densities = list(self.config.get("matrix_densities") or [self.config.get("avg_degree", 10)])
        out = []
        for mode in modes:
            for count in dict.fromkeys(max(1, int(w)) for w in workers):
                for size in dict.fromkeys(max(100, int(s)) for s in sizes):
                    for density in dict.fromkeys(max(1, int(d)) for d in densities):
                        cfg = deepcopy(self.config)
                        cfg.pop("experiment_matrix", None)
                        cfg["mode"] = mode
                        cfg["n_workers"] = count
                        cfg["size"] = size
                        if cfg.get("algorithm") == "graph":
                            cfg["avg_degree"] = density
                        cfg["repetitions"] = 1
                        out.append(cfg)
        return out

    @Slot()
    def run(self):
        """Execute the configured experiment(s) in the background thread."""
        try:
            self.started_run.emit(self.config)
            rows = []

            data = self.preloaded_data
            configs = self._configs_to_run()
            reps = max(1, int(self.config.get("repetitions", 1))) if len(configs) == 1 else 1
            if data is None and (reps > 1 or len(configs) > 1):
                self.event_logged.emit("Preparing dataset for repetitions...")
                data, summary = generate_or_load_dataset(self.config)
                self.event_logged.emit(summary)

            for cfg_index, cfg in enumerate(configs, 1):
                for rep in range(1, reps + 1):
                    if self._stop_event.is_set():
                        self.event_logged.emit("Experiment stopped by user.")
                        break

                    run_label = f"Workflow item {cfg_index}/{len(configs)}" if len(configs) > 1 else ""
                    if run_label:
                        self.event_logged.emit(f"--- {run_label}: {cfg['mode']} / {cfg['n_workers']} workers ---")

                    if reps > 1:
                        self.event_logged.emit(f"--- Repetition {rep}/{reps} ---")

                    run_data = data
                    if len(configs) > 1:
                        run_data, summary = generate_or_load_dataset(cfg)
                        self.event_logged.emit(summary)

                    def on_event(e):
                        self.event_logged.emit(str(e))

                    def on_progress(done, total, rnd):
                        self.progress_updated.emit(int(done), int(total), rnd)

                    t0 = time.perf_counter()
                    row = execute_experiment(
                        cfg,
                        event_callback=on_event,
                        progress_callback=on_progress,
                        data=run_data,
                        stop_event=self._stop_event,
                    )
                    elapsed = time.perf_counter() - t0
                    row["repetition"] = rep
                    row["workflow_item"] = cfg_index if len(configs) > 1 else None
                    rows.append(row)
                    self.event_logged.emit(
                        f"Completed {row['algorithm']} ({row['mode']}) in {row['time']:.3f}s "
                        f"[wall {elapsed:.3f}s]"
                    )
                if self._stop_event.is_set():
                    break

            if rows:
                add_speedup(rows)
            self.run_completed.emit(rows)
        except Exception as exc:
            if self._stop_event.is_set():
                self.event_logged.emit("Execution stopped cooperatively; completed results were preserved.")
                self.run_completed.emit(rows)
                return
            tb = traceback.format_exc()
            self.run_failed.emit(f"{exc}\n\n{tb}")
