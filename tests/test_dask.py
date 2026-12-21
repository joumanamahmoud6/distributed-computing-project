import numpy as np

from execution.runner import (
    build_graph_input,
    build_kmeans_input,
    run_experiment,
    same_results,
)


def test_dask_kmeans_matches_sequential():
    data = build_kmeans_input(180, 3, seed=7, data_source="generate")
    seq = run_experiment("kmeans", "sequential", size=180, k=3, max_iter=8,
                         data=data, data_source="generate")
    dask = run_experiment("kmeans", "dask", size=180, k=3, n_workers=2,
                          chunk_size=37, max_iter=8, scheduling="dynamic",
                          data=data, data_source="generate")
    assert same_results("kmeans", seq, dask)
    assert dask["raw"]["summary"]["backend"] == "dask"
    assert dask["tasks_completed"] > 0


def test_dask_graph_matches_sequential_static_and_dynamic():
    data = build_graph_input(100, avg_degree=3, seed=8, data_source="generate")
    seq = run_experiment("graph", "sequential", size=100, max_iter=15,
                         data=data, data_source="generate")
    rows = []
    for scheduling in ("static", "dynamic"):
        row = run_experiment("graph", "dask", size=100, n_workers=2,
                             chunk_size=19, max_iter=15, scheduling=scheduling,
                             data=data, data_source="generate")
        rows.append(row)
        assert same_results("graph", seq, row, atol=1e-5)
        assert row["tasks_completed"] > 0
        assert len(row["worker_times"]) == 2
    # Both are real policies: static is fixed round-robin assignment, while
    # dynamic is free-worker completion order (and may assign a different mix).
    assert all(r["raw"]["monitor_records"] for r in rows)


def test_dask_one_worker_and_uneven_chunks():
    data = build_kmeans_input(53, 2, seed=9, data_source="generate")
    row = run_experiment("kmeans", "dask", size=53, k=2, n_workers=1,
                         chunk_size=17, max_iter=3, data=data,
                         data_source="generate", scheduling="static",
                         load_balancing=True)
    assert row["workers"] == 1
    assert row["tasks_completed"] >= 4
    assert np.isfinite(row["raw"]["sse"])
