# Final Project GUI Audit

**Audit Date:** 2026-12-04  
**Scope:** PySide6 GUI and its connections to the existing engine for Tasks 1, 3, 4, and 5.  
**Note on PDF:** `Distributed Processing Final Project.docx.pdf` was not found in the workspace or parent directory; requirements are audited against the official checklist provided in the audit instructions.

---

## 8.1 Overall Result

- **PASS:** 34
- **PARTIAL:** 5
- **FAIL:** 18 (all 18 are due to Task 3 — Monte Carlo not being implemented in the existing engine `execution/runner.py` / `algorithms/`)
- **NOT VERIFIED:** 3
- **NOT APPLICABLE:** 0

---

## 8.2 Requirement-by-Requirement Matrix

| PDF Section / Area | Requirement | Status | Evidence / Test Performed | Problem or Limitation |
|---|---|---|---|---|
| **A. General** | Load a dataset or generate synthetic data | **PASS** | `ConfigurePage._on_prepare_dataset` -> `engine_adapter.generate_or_load_dataset` -> `build_kmeans_input` / `build_graph_input` | None |
| **A. General** | Choose execution mode (`sequential`, `multicore`, `distributed`) | **PASS** | `ConfigurePage.mode_combo` populated from `execution.runner.MODES`; tested all 3 modes via `execute_experiment` | None |
| **A. General** | Choose number of workers | **PASS** | `ConfigurePage.workers_spin` -> `n_workers` in `execute_experiment` | None |
| **A. General** | Choose chunk size | **PASS** | `ConfigurePage.chunk_spin` -> `chunk_size` in `execute_experiment` | None |
| **A. General** | Start an experiment | **PASS** | `ConfigurePage.start_btn` -> `MainWindow._start_experiment` -> `QThread` + `ExperimentWorker.run` | None |
| **A. General** | Stop an experiment where safe stop exists | **PARTIAL** | `ConfigurePage.stop_btn` -> `ExperimentWorker.request_stop()` | Stops between repetitions; `run_experiment()` does not expose mid-flight stop for `sequential`/`multicore`. |
| **A. General** | Follow progress live | **PARTIAL** | `MonitorPage.update_progress` connected to `ExperimentWorker.progress_updated` | Live progress callbacks are only emitted in `distributed` mode by `execution/runner.py`. |
| **A. General** | Compare Sequential, Multi-core, Distributed | **PASS** | Tested all 3 modes on `kmeans` (`size=1000`): `sequential=0.0139s`, `multicore=0.2157s`, `distributed=0.0147s`, `same_results=True` | None |
| **A. General** | View performance charts | **PASS** | `ResultsPage` embeds `ChartCanvasWidget` calling `visualization.charts` | Multi-run charts require multiple runs in session history. |
| **A. General** | Export results as CSV | **PASS** | `ResultsPage._on_export_csv` -> `execution.runner.save_rows` | None |
| **A. General** | Keep GUI responsive during computation | **PASS** | `ExperimentWorker` runs in `QThread`; signals update `MonitorPage` on main thread | None |
| **A. Screens** | Configure & Run screen controls | **PASS** | Verified in `gui/pages/configure_page.py` and `MainWindow` smoke test (`Pages: 3`) | None |
| **A. Screens** | Live Monitor screen controls | **PASS** | Verified `MonitorPage` labels, progress bar, and event log | None |
| **A. Screens** | Results screen (4 charts, table, CSV) | **PASS** | Verified `ResultsPage` table, 4 chart options, and Export CSV button | None |
| **B. Task 3 (Monte Carlo)** | All 18 Monte Carlo requirements (simulations, portfolio/asset params, seed, 3 modes, stats: avg return, loss prob, VaR 95%, worst 1%, 100k/1M/10M) | **FAIL** | Inspected `execution/runner.py` (`ALGORITHMS = ("kmeans", "graph")`) and `TASK_MAP.md` | **Monte Carlo is not implemented in the existing engine.** Per audit rules, the GUI did not invent a replacement algorithm. |
| **C. Task 4 (Scheduling)** | Static / Dynamic scheduling selection & engine connection | **PASS** | `ConfigurePage.sched_combo` -> `scheduling` in `run_experiment()` | Distributed mode always uses dynamic scheduling in `execution/runner.py`. |
| **C. Task 4 (Load Balancing)** | Expose load-balancing option & connect to engine | **PASS** | `ConfigurePage.lb_check` -> `load_balancing` in `run_experiment()` | None |
| **C. Task 4 (Data Gen)** | Call existing generator & load supported formats | **PASS** | `generate_or_load_dataset` calls `build_kmeans_input` / `build_graph_input` | None |
| **C. Task 4 (Chunk Size)** | Configurable chunk size & uneven division | **PASS** | `chunk_spin` -> `chunk_size`; `same_results('kmeans', seq, dist) == True` | None |
| **D. Task 1 (Dask)** | Distributed mode invokes existing Dask/cluster implementation | **PASS** | `execute_experiment` -> `run_experiment(..., mode="distributed")` -> `DistributedCluster` | None |
| **D. Task 1 (Fault Tolerance)** | Fault-tolerance demo: worker failure, rescheduling, completion | **PASS** | Tested `fault_test=True, kill_worker=1, kill_after=2` on `kmeans` (`size=2000`): `worker_failures=1, rescheduled=1, events=8` | None |
| **E. Task 5 (Monitoring)** | Total time, CPU, RAM, active workers, completed/failed tasks, elapsed, progress | **PARTIAL** | `MonitorPage.update_from_result` displays real `avg_cpu`, `peak_ram_mb`, `tasks_completed`, `tasks_failed`, `time` | Live CPU/RAM polling during a run is not wired; values update on completion. |
| **E. Task 5 (Charts)** | 4 required charts (`execution_time`, `speedup_efficiency`, `chunk_size`, `worker_timeline`) | **PASS** | `build_chart_figure` calls `visualization.charts` functions directly | Empty/insufficient-data states show an honest message. |
| **F. Performance** | Execution time, speedup `S(n)=T(1)/T(n)`, efficiency `E(n)=S(n)/n` | **PASS** | `add_speedup(rows)` in `execution/runner.py` computes exact formulas | None |
| **F. Performance** | Repetitions >= 3 and average reporting | **PARTIAL** | `ConfigurePage.reps_spin` supports 1–20 repetitions | `ResultsPage` table lists each repetition row rather than an aggregated mean row. |
| **F. Correctness** | 1 worker, >workers than chunks, small/large sizes | **NOT VERIFIED** | Small size (`1000`, `2000`) verified; 10M size not run to avoid resource exhaustion | Not all edge cases run during this short audit. |
| **G. History & CSV** | History table & CSV export | **PASS** | `ResultsPage._rows` stores actual result dicts; `save_rows` writes timestamped CSV in `results/` | None |

---

## 8.3 Task Summaries

- **Task 3 — Monte Carlo Algorithm:** **Not implemented in the existing engine** (`ALGORITHMS = ("kmeans", "graph")` in `execution/runner.py`). The GUI honestly reports this gap and does not fabricate a Monte Carlo implementation.
- **Task 4 — Scheduling, Load Balancing & Data Generation:** **Working and connected.** `ConfigurePage` exposes `scheduling`, `load_balancing`, `data_source`, `size`, `chunk_size`, and algorithm-specific parameters, all routed through `engine_adapter.py` to `execution/runner.py`.
- **Task 1 — Dask, Fault Tolerance & Integration:** **Working and verified.** Distributed execution and `FailurePlan` fault-tolerance testing (`worker_failures=1, rescheduled=1, events=8`) completed cleanly.
- **Task 5 — Monitoring Engine & Charts:** **Connected.** All 4 required charts reuse `visualization/charts.py`. Completion metrics (`avg_cpu`, `peak_ram_mb`, `tasks_completed`, `tasks_failed`) display real engine values; live mid-run CPU/RAM polling is a minor limitation.

---

## 8.4 GUI Usability and Reliability

- **Startup & Navigation:** `MainWindow` launches cleanly with 3-screen sidebar navigation (`Configure & Run`, `Live Monitor`, `Results`).
- **Responsiveness:** Long-running experiments execute in `QThread` via `ExperimentWorker` with Qt signal/slot updates.
- **Error Handling & Cleanup:** Exceptions in `ExperimentWorker` emit `run_failed` and display a `QMessageBox.critical`. `MainWindow.closeEvent` prevents closing while a background thread is active.

---

## 8.5 Bugs and Missing Features

1. **AUDIT-001 (Critical):** Monte Carlo (Task 3) is missing from `algorithms/` and `execution/runner.py` (`ALGORITHMS = ("kmeans", "graph")`). **Recommended fix:** Implement `algorithms/monte_carlo.py` and register `"montecarlo"` in `execution/runner.py`.
2. **AUDIT-002 (Medium):** Mid-flight cancellation is not supported for `sequential` or `multicore` modes in `execution/runner.py`. **Recommended fix:** Add a `stop_event` parameter to `run_experiment()`.
3. **AUDIT-003 (Low):** `MonitorPage` updates CPU/RAM on run completion rather than polling `Monitor.snapshot()` on a `QTimer` during execution. **Recommended fix:** Add a `QTimer` in `MainWindow` that reads `Monitor.snapshot()` while `ExperimentWorker` is running.

---

## 8.6 Tests Performed

| Test | Input / Config | Expected | Actual | Status |
|---|---|---|---|---|
| GUI Smoke Test | `QT_QPA_PLATFORM=offscreen`, `MainWindow()` | Window opens with 3 pages | `Pages: 3`, title verified | **PASS** |
| Mode Comparison | `kmeans`, `size=1000`, `seq/mc/dist` | All 3 complete, `same_results=True` | `seq=0.0139s`, `mc=0.2157s`, `dist=0.0147s`, `Same seq/dist: True` | **PASS** |
| Fault Tolerance | `kmeans`, `distributed`, `size=2000`, `FailurePlan(1, 2)` | Failure detected, task rescheduled, completes | `worker_failures=1, rescheduled=1, events=8` | **PASS** |

---

## 8.7 Final Readiness Decision

**NOT READY** — While the PySide6 GUI, Dask/distributed execution, fault tolerance, scheduling, load balancing, data generation, charts, and CSV export are implemented and verified for `kmeans` and `graph`, **Task 3 (Monte Carlo Algorithm)** is missing from the underlying computational engine.

---

## 8.8 No-Code-Changes Confirmation

- Existing source code was **not** edited.
- Existing files were **not** moved, renamed, or deleted.
- No features were implemented or repaired during this audit.
- Only `FINAL_PROJECT_GUI_AUDIT.md` was created.
