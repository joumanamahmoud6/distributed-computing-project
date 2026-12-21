# Dask Integration Implementation Report

## Files created

- `execution/dask_engine.py` — standalone Dask `LocalCluster`/`Client` backend for K-Means and CSR Graph workloads.
- `tests/test_dask.py` — Dask correctness, scheduling, uneven-chunk, one-worker, and monitoring tests.
- `DASK_INTEGRATION.md` — architecture, installation, CLI/GUI usage, scheduling, balancing, fault tolerance, monitoring, and test documentation.
- `IMPLEMENTATION_REPORT.md` — this report.

## Files modified

- `execution/runner.py` — added `mode="dask"`, Dask dispatch, common monitoring callbacks, and preserved result/CSV interfaces.
- `gui/integration/engine_adapter.py` — routes Dask settings and fault-test callbacks through the existing GUI adapter.
- `gui/pages/configure_page.py` — exposes Dask mode and threads-per-worker configuration in the existing configuration screen and summary.
- `main.py` — adds Dask to CLI run mode and four-backend comparisons.
- `requirements.txt` — adds compatible `dask`, `distributed`, and the existing GUI's `PySide6` dependency.

## Implemented features

Dask runs as an independent fourth backend; the original sequential, multicore, and custom distributed engines remain intact. The backend creates and closes a configurable `LocalCluster` and `Client`, supports worker count, threads per worker, process isolation, memory limits, retries, static and dynamic scheduling, and load-balancing order.

K-Means scatters the input points once, submits existing `kmeans_task` chunk work, aggregates partial sums/counts/SSE, and uses the existing `kmeans_iterate` convergence behavior. Graph execution reuses the existing CSR BFS, PageRank, and Degree chunk functions and synchronizes PageRank iterations through the existing helper.

Static scheduling pins predefined task groups to workers. Dynamic scheduling submits unpinned futures for free-worker dispatch. Existing cost estimators are used for optional heaviest-first submission, and actual task records retain worker assignment and timing for workload statistics and charts.

Dask task retries are enabled. The explicit fault-test path uses process-isolated workers, terminates a selected worker, and records the injected failure and retry/recomputation outcome. The GUI continues to use the existing QThread and Qt signal architecture, with Dask progress and events forwarded through existing callbacks.

## Tests executed

```bash
python -m pytest -q
python -m compileall -q .
python main.py run --algorithm kmeans --mode dask --size 120 --workers 2 --chunk 30 --data-source generate
QT_QPA_PLATFORM=offscreen python -c 'from PySide6.QtWidgets import QApplication; from gui.main_window import MainWindow; app=QApplication([]); w=MainWindow(); print([w.configure_page.mode_combo.itemText(i) for i in range(w.configure_page.mode_combo.count())])'
```

Results:

- `17 passed, 8 warnings` in the full test suite.
- Dask K-Means CLI run completed and wrote both result CSV and task CSV.
- GUI smoke test displayed `sequential`, `multicore`, `distributed`, and `dask`.
- Full project compilation completed successfully.
- Actual Dask worker-failure probe completed successfully with `worker_failures=1`, `rescheduled=1`, and no failed final tasks.

The warnings are existing multiprocessing deprecation warnings from the original multicore tests.

## Known limitations

Dask uses `processes=False` by default for safe embedding in the PySide GUI and test runners; process-isolated workers can be enabled with `dask_processes=True` or are selected automatically for the explicit failure-plan demonstration. Dask scheduler/worker diagnostics may emit a transient communication-close log when a worker is intentionally terminated; the experiment still completes through retry/recomputation.

A Dask worker address may change after a scheduler restart, so worker timeline IDs are normalized to the worker set observed when the cluster starts. Coordinator failure is not claimed to be recoverable. The existing project does not implement Monte Carlo, so this integration continues to support the existing K-Means and Graph algorithms only.

## Launch commands

```bash
cd "/home/ubuntu/Distributedproject/Distributed project"
python -m pip install -r requirements.txt
python main.py run --algorithm kmeans --mode dask --size 10000 --workers 4 --chunk 1000
python main.py run --algorithm graph --mode dask --size 5000 --workers 4 --chunk 250 --scheduling static --load-balancing
python main.py compare --algorithm kmeans --size 10000 --workers 4 --no-charts
python -m pytest -q
QT_QPA_PLATFORM=offscreen python -m gui.main
```
