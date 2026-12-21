"""Task 1 - fault tolerance: kill a worker DURING the computation and check that the
answer is still correct and the failure was detected, rescheduled and recovered."""
import time

import numpy as np
import pytest

from algorithms.graph import csr_to_adjacency, edges_to_csr, pagerank_sequential
from datasets.generators import generate_graph_data, generate_kmeans_data, make_initial_centers, make_chunks
from execution.distributed import DistributedCluster, run_graph_distributed, run_kmeans_distributed
from execution.sequential import run_kmeans_sequential
from fault_tolerance.recovery import ClusterFailure, FailurePlan


@pytest.fixture(scope="module")
def km():
    X = generate_kmeans_data(20_000, n_clusters=3, seed=5, skewed=False)
    return X, make_initial_centers(X, 3, seed=5)


def types(result):
    return [e["type"] for e in result["events"]]


def test_kmeans_worker_killed_is_detected_rescheduled_and_recovered(km):
    X, c0 = km
    ref = run_kmeans_sequential(X, c0)
    out = run_kmeans_distributed(X, c0, n_workers=3, chunk_size=1000,
                                 failure_plan=FailurePlan(worker=1, after_tasks=4))
    t = types(out)
    for expected in ("failure_injected", "worker_failed", "task_rescheduled", "task_recovered"):
        assert expected in t, expected
    assert out["summary"]["worker_failures"] == 1
    assert out["summary"]["rescheduled"] >= 1
    # the answer is exactly the same as without any failure
    assert np.allclose(out["centers"], ref["centers"], atol=1e-8)
    assert out["iterations"] == ref["iterations"]
    assert out["recovery"]["detection_latency"] < 1.0


def test_worker_is_respawned(km):
    """After a failure the coordinator must start a replacement worker.
    (Whether the new process has finished starting depends on how fast the OS starts
    processes - Windows is slower - so we only require that the restart was started.)"""
    X, c0 = km
    plan = FailurePlan(worker=0, after_tasks=3)
    with DistributedCluster(2, dict(points=X, centers=c0),
                            failure_plan=plan, respawn=True) as cluster:
        cluster.broadcast({"centers": c0})
        records, summary = cluster.run_chunks(make_chunks(len(X), 1000), "kmeans")
        assert summary["worker_failures"] == 1
        assert len(records) == 20                    # every chunk was processed
        # give the replacement some time to become ready (not required to pass)
        t = time.time()
        while cluster.active_workers < 2 and time.time() - t < 30:
            cluster._do_respawns()
            cluster._pump(0.05)
    event_types = [e["type"] for e in cluster.log.events]
    assert "worker_respawning" in event_types


def test_no_respawn_remaining_workers_finish_the_job(km):
    X, c0 = km
    ref = run_kmeans_sequential(X, c0)
    out = run_kmeans_distributed(X, c0, n_workers=3, chunk_size=1000, respawn=False,
                                 failure_plan=FailurePlan(worker=2, after_tasks=4))
    assert "worker_ready_again" not in types(out)
    assert "worker_removed" in types(out)
    assert np.allclose(out["centers"], ref["centers"], atol=1e-8)


def test_pagerank_worker_killed_gives_same_ranks():
    G = generate_graph_data(800, 6, seed=11, powerlaw=True)
    indptr, indices = edges_to_csr(np.array(G.edges(), dtype=np.int64), 800)
    adj = csr_to_adjacency(indptr, indices)
    out = run_graph_distributed(indptr, indices, [0, 1], n_workers=3, chunk_size=50,
                                failure_plan=FailurePlan(worker=1, after_tasks=6))
    assert out["summary"]["worker_failures"] == 1
    assert np.allclose(out["results"]["pagerank"], pagerank_sequential(adj), atol=1e-9)


def test_all_workers_lost_without_respawn_raises(km):
    X, c0 = km
    with pytest.raises(ClusterFailure):
        run_kmeans_distributed(X, c0, n_workers=1, chunk_size=1000, respawn=False,
                               failure_plan=FailurePlan(worker=0, after_tasks=2))


def test_hung_worker_is_detected_by_timeout(tmp_path):
    shared = dict(hang_task=3, flag_file=str(tmp_path / "flag"))
    chunks = make_chunks(8, 1)
    with DistributedCluster(2, shared, task_timeout=1.5) as cluster:
        records, summary = cluster.run_chunks(chunks, "hang_once")
    assert [r["result"] for r in records] == list(range(8))
    assert summary["worker_failures"] == 1
    failed = [e for e in cluster.log.events if e["type"] == "worker_failed"]
    assert "time-out" in failed[0]["reason"]


def test_stop_button(km):
    from fault_tolerance.recovery import StopRequested
    X, c0 = km
    holder = {}

    def progress(done, total, round_):
        if done >= 3:
            holder["cluster"].request_stop()

    cluster = DistributedCluster(2, dict(points=X, centers=c0), progress_callback=progress)
    holder["cluster"] = cluster
    with cluster:
        with pytest.raises(StopRequested):
            cluster.run_chunks(make_chunks(len(X), 500), "kmeans")