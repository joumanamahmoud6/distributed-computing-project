"""GUI-side adapter that connects the PySide6 interface to the existing project engine.

Do not put computational algorithms here; this module only imports and calls
the existing functions in `execution/`, `datasets/`, `fault_tolerance/`,
`monitoring/`, and `visualization/`.
"""

import os
import numpy as np

from algorithms.graph import edges_to_csr
from datasets.generators import make_initial_centers

# PATH TO EXISTING EXPERIMENT RUNNER & CSV EXPORT:
# Keep execution/runner.py in its current location.
# Update this import only if execution/runner.py is moved or renamed.
from execution.runner import (
    ALGORITHMS,
    MODES,
    SCHEDULING,
    add_speedup,
    build_graph_input,
    build_kmeans_input,
    run_experiment,
    same_results,
    save_rows,
    save_task_records,
)

# PATH TO EXISTING DATASET GENERATORS:
from datasets.generators import DATA_DIR, DATA_SOURCES

# PATH TO EXISTING FAULT-TOLERANCE PLAN:
from fault_tolerance.recovery import FailurePlan, StopRequested

# PATH TO EXISTING MONITORING ENGINE:
from monitoring import Monitor, machine_info

# PATH TO EXISTING CHARTING MODULE:
from visualization.charts import (
    plot_chunk_size,
    plot_execution_time,
    plot_speedup_efficiency,
    plot_worker_timeline,
    plot_scalability,
    plot_worker_utilization,
    plot_memory_consumption,
    results_to_frame,
)


def get_supported_algorithms():
    """Return the tuple of algorithms supported by execution.runner.ALGORITHMS."""
    return ALGORITHMS


def get_supported_modes():
    """Return the tuple of execution modes supported by execution.runner.MODES."""
    return MODES


def get_supported_scheduling():
    """Return the tuple of scheduling modes supported by execution.runner.SCHEDULING."""
    return SCHEDULING


def get_data_sources():
    """Return the tuple of data sources supported by datasets.generators.DATA_SOURCES."""
    return DATA_SOURCES


def load_dataset_file(path, config):
    """Load a user dataset into the same tuple format as generated datasets.

    K-Means accepts a numeric ``.npy`` or CSV matrix. Graph accepts the project's
    ``.npz`` format containing ``edges`` and ``n_nodes``.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    algo = config["algorithm"]
    if algo == "kmeans":
        X = np.loadtxt(path, delimiter=",") if path.lower().endswith(".csv") else np.load(path)
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] == 0:
            raise ValueError("K-Means upload must be a non-empty 2D numeric matrix")
        centers = make_initial_centers(X, config["k"], seed=config["seed"])
        return (X, centers), f"Uploaded K-Means dataset: {X.shape[0]:,} x {X.shape[1]}"
    if not path.lower().endswith(".npz"):
        raise ValueError("Graph upload must be an .npz file with edges and n_nodes")
    loaded = np.load(path)
    if "edges" not in loaded or "n_nodes" not in loaded:
        raise ValueError("Graph .npz must contain edges and n_nodes arrays")
    indptr, indices = edges_to_csr(loaded["edges"], int(loaded["n_nodes"]))
    n = len(indptr) - 1
    sources = list(range(min(config.get("n_sources", 3), n)))
    return (indptr, indices, sources, len(loaded["edges"])), \
        f"Uploaded graph dataset: {n:,} nodes, {len(loaded['edges']):,} edges"


def generate_or_load_dataset(config):
    """Call the existing build_kmeans_input or build_graph_input function.

    CONNECT THE GUI INPUTS HERE:
    All arguments come from the Configure & Run page controls.
    """
    algo = config["algorithm"]
    if algo == "kmeans":
        data = build_kmeans_input(
            size=config["size"],
            k=config["k"],
            seed=config["seed"],
            skewed=config["skewed"],
            n_clusters=config["n_clusters"],
            n_features=config["n_features"],
            data_source=config["data_source"],
            save_data=config["save_data"],
        )
        X, centers = data
        return data, f"K-Means dataset: {X.shape[0]:,} points x {X.shape[1]} features (k={len(centers)})"
    else:
        data = build_graph_input(
            size=config["size"],
            avg_degree=config["avg_degree"],
            seed=config["seed"],
            powerlaw=config["powerlaw"],
            data_source=config["data_source"],
            save_data=config["save_data"],
        )
        indptr, indices, sources, n_edges = data
        return data, f"Graph dataset: {len(indptr) - 1:,} nodes, {n_edges:,} edges"


def execute_experiment(config, event_callback=None, progress_callback=None, data=None,
                       stop_event=None):
    """Run one experiment using execution.runner.run_experiment.

    CONNECT TO THE EXISTING ENGINE HERE:
    Translates the GUI configuration dict into the exact keyword arguments
    accepted by execution.runner.run_experiment().
    """
    kwargs = dict(
        algorithm=config["algorithm"],
        mode=config["mode"],
        size=config["size"],
        k=config["k"],
        n_workers=config["n_workers"],
        chunk_size=config["chunk_size"],
        seed=config["seed"],
        scheduling=config["scheduling"],
        avg_degree=config["avg_degree"],
        powerlaw=config["powerlaw"],
        load_balancing=config["load_balancing"],
        data_source=config["data_source"],
        save_data=config["save_data"],
        n_clusters=config["n_clusters"],
        n_features=config["n_features"],
        skewed=config["skewed"],
        data=data,
    )
    if stop_event is not None:
        kwargs["stop_event"] = stop_event

    # Fault-tolerance test is valid for the two distributed backends.
    if config["mode"] in ("distributed", "dask") and config.get("fault_test"):
        kwargs["failure_plan"] = FailurePlan(
            worker=config.get("kill_worker", 1),
            after_tasks=config.get("kill_after", 4),
        )

    if config["mode"] == "dask":
        kwargs["threads_per_worker"] = config.get("threads_per_worker", 1)
        kwargs["processes"] = config.get("dask_processes", False)
        kwargs["max_retries"] = config.get("dask_max_retries", 2)

    if config["mode"] in ("distributed", "dask"):
        if event_callback is not None:
            kwargs["event_callback"] = event_callback
        if progress_callback is not None:
            kwargs["progress_callback"] = progress_callback

    # RECEIVE THE EXISTING ENGINE RESULTS HERE:
    # Returns the result dict produced by execution.runner.run_experiment().
    return run_experiment(**kwargs)
