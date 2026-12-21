"""Integration layer (Task 1): ONE function that runs any algorithm in any mode and
returns the same kind of result - this is what main.py and the GUI call.

    run_experiment("kmeans", "distributed", size=100_000, k=5, n_workers=4, ...)
    run_experiment("graph",  "multicore",   size=20_000,  n_workers=4,
                   scheduling="static", load_balancing=True, chunk_size=2_000)

algorithm      : "kmeans" | "graph"            (Monte Carlo: add the same way, see TODO below)
mode           : "sequential" | "multicore" | "distributed"
scheduling     : "static" | "dynamic"   (multicore: Pool.map / imap_unordered for K-Means,
                 static_plan / run_dynamic for Graph; the distributed mode always hands the
                 next chunk to a free worker = dynamic)
load_balancing : True -> chunks are distributed with balanced_plan() (multicore) or handed
                 out heaviest-first (distributed); also accepted: scheduling="balanced"
chunk_size     : points (K-Means) or nodes (Graph) per task; the last chunk may be smaller
data_source    : "auto" (saved dataset if it exists, else generate) | "saved" | "generate"
"""
import csv
import json
import os
import time

import numpy as np

from algorithms.graph import csr_to_adjacency, edges_to_csr
from datasets.generators import (DATA_DIR, DATA_SOURCES, graph_dataset_name, kmeans_dataset_name,
                                 load_or_generate_graph, load_or_generate_kmeans,
                                 make_chunks, make_initial_centers)
from execution.distributed import run_graph_distributed, run_kmeans_distributed
from execution.multiprocessing import run_graph_multicore, run_kmeans_multicore
from execution.sequential import run_graph_sequential, run_kmeans_sequential
from load_balancing.balancer import worker_workloads
from monitoring import Monitor
from monitoring.performance import to_monitor_records
from fault_tolerance.recovery import StopRequested

ALGORITHMS = ("kmeans", "graph")
MODES = ("sequential", "multicore", "distributed", "dask")
SCHEDULING = ("static", "dynamic")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

# Column order of the CSV files (extra columns of a row are appended, sorted, after these)
CSV_COLUMNS = ["algorithm", "mode", "size", "workers", "chunk_size", "scheduling",
               "scheduling_requested", "load_balancing", "dataset_id", "dataset_source",
               "time", "avg_cpu", "peak_ram_mb", "speedup", "efficiency",
               "tasks_completed", "tasks_failed", "tasks_pending",
               "utilization", "worker_utilization", "worker_times", "worker_tasks",
               "worker_load", "load_imbalance", "imbalance",
               "workers_active", "workers_inactive"]
JSON_COLUMNS = ("worker_utilization", "worker_times", "worker_tasks", "worker_load",
                "worker_ids")                     # lists are stored as JSON text in the CSV


def _run_monitored(func, label, n_workers=None, monitor=None, pass_monitor=False,
                   records_fn=None):
    """Run an existing execution function while collecting Task 5 metrics.
    func() or func(monitor) (pass_monitor=True: the engine reports pending / finished tasks
    live). records_fn(result) -> monitor-ready task records, added when the engine did
    not report them live. Returns (result, monitor summary)."""
    monitor = monitor or Monitor()
    monitor.start(label=label, n_workers=n_workers)
    result = None
    try:
        result = func(monitor) if pass_monitor else func()
    finally:
        monitor.stop()
    if records_fn is not None and not monitor.records and isinstance(result, dict):
        monitor.add_records(records_fn(result))
    total = result.get("total_time") if isinstance(result, dict) else None
    return result, monitor.summary(total_time=total)


# ------------------------------------------------------------------- data
def _check_source(data_source):
    if data_source not in DATA_SOURCES:
        raise ValueError(f"data_source must be one of {DATA_SOURCES}")


def build_kmeans_input(size, k, seed=42, skewed=False, n_clusters=3, n_features=2,
                       data_source="auto", save_data=False):
    """K-Means points + initial centers. A saved dataset (datasets/km_*.npy) is used when it
    exists - nothing is generated then; the same seed always gives the same data."""
    _check_source(data_source)
    X, _ = load_or_generate_kmeans(size, seed=seed, n_clusters=n_clusters,
                                   n_features=n_features, skewed=skewed,
                                   source=data_source, save=save_data)
    return X, make_initial_centers(X, k, seed=seed)


def build_graph_input(size, avg_degree=10, seed=42, powerlaw=True, n_sources=3,
                      data_source="auto", save_data=False):
    """Graph as CSR arrays. Uses a saved dataset (datasets/graph_*.npz) when it exists.
    The number of nodes comes from the dataset, so nodes without edges are kept."""
    _check_source(data_source)
    edges, n, _ = load_or_generate_graph(size, avg_degree, seed=seed, powerlaw=powerlaw,
                                         source=data_source, save=save_data)
    indptr, indices = edges_to_csr(edges, n)
    return indptr, indices, list(range(min(n_sources, n))), len(edges)


def _dataset_info(algorithm, size, seed, k, avg_degree, powerlaw, skewed, n_clusters,
                  n_features, data_source, provided):
    """(dataset_id, origin) of the data of an experiment - for the results table."""
    if algorithm == "kmeans":
        name = kmeans_dataset_name(size, seed, n_clusters, n_features, skewed)
    else:
        name = graph_dataset_name(size, avg_degree, powerlaw, seed) + ".npz"
    if provided:
        return name[:-4], "provided"
    exists = os.path.exists(os.path.join(DATA_DIR, name))
    return name[:-4], "saved" if (data_source != "generate" and exists) else "generated"


# ------------------------------------------------------------ experiments
def run_experiment(algorithm, mode, size=100_000, k=5, n_workers=4, chunk_size=10_000,
                   seed=42, max_iter=100, tol=1e-6, scheduling="dynamic",
                   avg_degree=10, powerlaw=True, n_sources=3,
                   data=None, load_balancing=False, data_source="auto", save_data=False,
                   n_clusters=3, n_features=2, skewed=False, baseline_time=None,
                   **cluster_kwargs):
    """Run one experiment and return ONE row (dict) with everything that is saved to the CSV.

    data          : output of build_*_input (to reuse the same data in several modes);
                    otherwise the data is loaded (data_source) or generated here.
    baseline_time : sequential time of the same problem -> speedup / efficiency are filled
                    (see add_speedup() to do it for a list of rows).
    cluster_kwargs (distributed/dask mode): backend-specific settings such as
                    respawn, max_retries, task_timeout, threads_per_worker,
                    processes, failure_plan, event_callback, progress_callback.

    row["raw"] is the full result; it also holds raw["monitor_records"] (one dict per task:
    worker, start, end, duration, ok, chunk, cost - the data of the worker-timeline chart)
    and raw["worker_report"] (status / tasks / busy time / utilization of every worker)."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"algorithm must be one of {ALGORITHMS}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    _check_source(data_source)
    if scheduling == "balanced":                          # alias: scheduling + load balancing
        scheduling, load_balancing = "static", True
    if scheduling not in SCHEDULING:
        raise ValueError(f"scheduling must be one of {SCHEDULING} (or 'balanced')")
    if mode != "sequential":
        if not isinstance(n_workers, int) or n_workers < 1:
            raise ValueError("n_workers must be a positive integer")
        if not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")

    # what really happens: the distributed mode always gives the next chunk to a free
    # worker (dynamic); a balanced multicore plan is fixed before the start (static)
    if mode == "sequential":
        effective, load_balancing = "none", False
    elif mode == "distributed":
        effective = "dynamic"
    else:
        effective = "static" if load_balancing else scheduling

    workers = 1 if mode == "sequential" else n_workers
    dataset_id, origin = _dataset_info(algorithm, size, seed, k, avg_degree, powerlaw, skewed,
                                       n_clusters, n_features, data_source, data is not None)
    row = dict(algorithm=algorithm, mode=mode, size=size, workers=workers,
               chunk_size=None if mode == "sequential" else chunk_size,
               scheduling=effective, scheduling_requested=scheduling,
               load_balancing=bool(load_balancing), seed=seed,
               dataset_id=dataset_id, dataset_source=origin)

    # live monitoring of the distributed mode: worker events + task progress
    monitor = Monitor()
    user_event, user_progress = (cluster_kwargs.pop("event_callback", None),
                                 cluster_kwargs.pop("progress_callback", None))
    stop_event = cluster_kwargs.pop("stop_event", None)
    stop_requested = stop_event.is_set if stop_event is not None else None

    def on_event(e):
        monitor.on_event(e)
        if user_event:
            user_event(e)

    def on_progress(done, total, rnd):
        monitor.on_progress(done, total, rnd)
        if user_progress:
            user_progress(done, total, rnd)

    live = dict(event_callback=on_event, progress_callback=on_progress)
    label = f"{algorithm}-{mode}"

    if algorithm == "kmeans":
        X, centers = data or build_kmeans_input(size, k, seed, skewed, n_clusters, n_features,
                                                data_source, save_data)
        row["k"] = k
        chunks = [(0, len(X))] if mode == "sequential" else make_chunks(len(X), chunk_size)
        indptr = None
        if mode == "sequential":
            run = lambda: run_kmeans_sequential(X, centers, max_iter, tol, stop_requested)
        elif mode == "multicore":
            run = lambda m: run_kmeans_multicore(X, centers, n_workers, chunk_size, max_iter,
                                                 tol, scheduling, load_balancing, monitor=m,
                                                 stop_requested=stop_requested)
        elif mode == "distributed":
            run = lambda: run_kmeans_distributed(X, centers, n_workers, chunk_size, max_iter,
                                                 tol, load_balancing=load_balancing,
                                                 stop_event=stop_event,
                                                 **{**cluster_kwargs, **live})
        else:
            try:
                from execution.dask_engine import run_kmeans_dask
            except ModuleNotFoundError as exc:
                if exc.name in ("dask", "distributed"):
                    raise RuntimeError(
                        "Dask mode requires the optional Dask dependencies. "
                        "Install them with: python -m pip install -r requirements.txt"
                    ) from exc
                raise
            run = lambda: run_kmeans_dask(X, centers, n_workers, chunk_size, max_iter, tol,
                                          scheduling=scheduling, load_balancing=load_balancing,
                                          stop_event=stop_event,
                                          **{**cluster_kwargs, **live})
        r, ms = _run_monitored(run, label, workers, monitor,
                               pass_monitor=(mode == "multicore"),
                               records_fn=lambda res: to_monitor_records(
                                   res.get("task_records", []), chunks, "kmeans"))
        row.update(time=r["total_time"], iterations=r["iterations"], quality_sse=r["sse"])
    else:
        indptr, indices, sources, n_edges = data or build_graph_input(
            size, avg_degree, seed, powerlaw, n_sources, data_source, save_data)
        row["edges"] = n_edges
        row["nodes"] = len(indptr) - 1
        if mode == "distributed":
            run = lambda: run_graph_distributed(indptr, indices, sources, n_workers,
                                                chunk_size, max_iter=max_iter, tol=tol,
                                                load_balancing=load_balancing,
                                                stop_event=stop_event,
                                                **{**cluster_kwargs, **live})
        elif mode == "dask":
            try:
                from execution.dask_engine import run_graph_dask
            except ModuleNotFoundError as exc:
                if exc.name in ("dask", "distributed"):
                    raise RuntimeError(
                        "Dask mode requires the optional Dask dependencies. "
                        "Install them with: python -m pip install -r requirements.txt"
                    ) from exc
                raise
            run = lambda: run_graph_dask(indptr, indices, sources, n_workers,
                                          chunk_size, max_iter=max_iter, tol=tol,
                                          scheduling=scheduling, load_balancing=load_balancing,
                                          stop_event=stop_event,
                                          **{**cluster_kwargs, **live})
        elif mode == "sequential":
            adjacency = csr_to_adjacency(indptr, indices)
            run = lambda: run_graph_sequential(adjacency, sources, max_iter=max_iter, tol=tol,
                                               stop_requested=stop_requested)
        else:     # multicore: the CSR graph goes straight to the schedulers
            run = lambda m: run_graph_multicore(None, sources, n_workers, chunk_size,
                                                max_iter=max_iter, tol=tol,
                                                scheduling=scheduling,
                                                load_balancing=load_balancing,
                                                indptr=indptr, indices=indices, monitor=m,
                                                stop_requested=stop_requested)
        r, ms = _run_monitored(run, label, workers, monitor, pass_monitor=(mode == "multicore"),
                               records_fn=lambda res: to_monitor_records(
                                   res.get("task_records", []), indptr=indptr))
        row.update(time=r["total_time"], time_bfs=r["times"]["bfs"],
                   time_pagerank=r["times"]["pagerank"], time_degree=r["times"]["degree"])

    summary = r.get("summary", {})                       # distributed / scheduled multicore
    # the records of the whole run on one timeline, with workload per worker (real values)
    records = monitor.records if monitor.records else []
    for rec in records:                                  # engines that report live have a cost
        rec.setdefault("cost", 0)
    load = worker_workloads(records, workers)
    row.update(tasks_completed=ms["completed_tasks"],
               tasks_failed=ms["failed_tasks"],
               tasks_pending=ms["pending_tasks"],
               utilization=ms["utilization"],
               utilization_rounds=summary.get("utilization"),
               imbalance=ms["imbalance"],
               worker_utilization=[round(u, 4) for u in _by_worker(ms, "utilization", workers)],
               worker_times=[round(b, 4) for b in _by_worker(ms, "busy", workers)],
               worker_tasks=load["tasks"],
               worker_load=load["load"],
               load_imbalance=load["load_imbalance"],
               workers_active=ms["workers_active"],
               workers_inactive=ms["workers_inactive"],
               worker_failures=summary.get("worker_failures"),
               rescheduled=summary.get("rescheduled"),
               bytes_sent=summary.get("bytes_sent"),
               bytes_received=summary.get("bytes_received"),
               communication_overhead=summary.get("communication_overhead",
                                                 summary.get("serialize_time")),
               startup_time=summary.get("startup_time"))
    row.update(peak_ram_mb=ms["peak_ram_mb"],
               avg_cpu=ms["avg_cpu"],
               max_workers=ms["max_workers"],
               avg_task_time=ms["avg_task_time"],
               max_task_time=ms["max_task_time"])
    if baseline_time:
        row["speedup"] = baseline_time / row["time"]
        row["efficiency"] = row["speedup"] / workers
    r["monitor_records"] = records
    r["worker_report"] = ms["worker_status"]
    r["monitor"] = ms
    row["raw"] = r                                       # full result (not saved to CSV)
    return row


def _by_worker(ms, key, n_workers):
    """List with one value per worker id 0..n_workers-1 (0 for a worker that did nothing)."""
    by_id = {w["worker"]: w[key] for w in ms["worker_status"]}
    return [by_id.get(w, 0.0) for w in range(n_workers)]


def same_results(algorithm, a, b, atol=1e-6):
    """Correctness check between two experiment rows (e.g. sequential vs distributed)."""
    ra, rb = a["raw"], b["raw"]
    if algorithm == "kmeans":
        return bool(np.allclose(ra["centers"], rb["centers"], atol=atol)
                    and np.isclose(ra["sse"], rb["sse"], rtol=1e-6))
    A, B = ra["results"], rb["results"]
    return bool(all(A["bfs"][s] == B["bfs"][s] for s in A["bfs"])
                and np.allclose(A["pagerank"], B["pagerank"], atol=1e-5)
                and np.allclose(A["degree"], B["degree"]))


def add_speedup(rows):
    """Fill speedup = T_sequential / T and efficiency = speedup / workers for every row that
    has a sequential row (same algorithm, size and dataset) in the list. Existing values
    are kept; rows without a baseline stay empty. Returns the rows."""
    base = {}
    for r in rows:
        if r.get("mode") == "sequential" and r.get("time"):
            key = (r["algorithm"], r["size"], r.get("dataset_id"))
            base[key] = min(base.get(key, r["time"]), r["time"])
    for r in rows:
        t = base.get((r.get("algorithm"), r.get("size"), r.get("dataset_id")))
        if t and r.get("time") and r.get("speedup") is None:
            r["speedup"] = t / r["time"]
            r["efficiency"] = r["speedup"] / r["workers"]
    return rows


def _csv_value(key, value):
    if key in JSON_COLUMNS and value is not None:
        return json.dumps(value)
    return value


def save_rows(rows, filename):
    """Save experiment rows to results/<filename> (CSV, without the raw result).
    Speedup / efficiency are added when a sequential row is in the list; the columns of
    CSV_COLUMNS come first, any other column of the rows follows (sorted)."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, filename)
    add_speedup(rows)
    clean = [{k: _csv_value(k, v) for k, v in r.items() if k != "raw"} for r in rows]
    present = {k for r in clean for k in r}
    fields = [c for c in CSV_COLUMNS if c in present] + sorted(present - set(CSV_COLUMNS))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(clean)
    return path


def save_task_records(row, filename):
    """Save the task log of one experiment: task, worker, start, end, duration (s), ok, chunk,
    cost - the real start/finish time of every task (results/<filename>)."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, filename)
    fields = ["task", "worker", "name", "round", "start", "end", "duration", "ok", "chunk", "cost"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(row["raw"].get("monitor_records", []))
    return path

# TODO (Monte Carlo member): add  algorithm == "montecarlo"  here in the same way and
# add "montecarlo" to ALGORITHMS; tasks are independent, so the distributed mode only
# needs a task function registered in algorithms/__init__.py (TASKS) and a driver like
# run_kmeans_distributed (no broadcast needed).
