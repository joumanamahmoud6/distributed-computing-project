"""Mode 1 - Sequential processing (one process, no parallelism)."""
import time
import numpy as np

from algorithms.kmeans import run_kmeans
from algorithms.graph import (bfs_sequential, pagerank_sequential,
                              degree_centrality_sequential)


def run_kmeans_sequential(X, centers, max_iter=100, tol=1e-6, stop_requested=None):
    """K-Means in one process (member's run_kmeans, mode='sequential')."""
    return run_kmeans(X, centers, mode="sequential", max_iter=max_iter, tol=tol,
                      stop_requested=stop_requested)


def run_graph_sequential(adjacency, sources, damping=0.85, max_iter=100, tol=1e-6,
                         stop_requested=None):
    """BFS + PageRank + Degree Centrality, one after the other (graph member's code).
    task_records = one record per phase (worker 0), the same record format as the other modes."""
    times, out, records = {}, {}, []

    def phase(name):
        records.append(dict(task=len(records), worker=0, name=name, ok=True,
                            start=phase.t0, end=time.time(), chunk=(0, len(adjacency))))

    phase.t0 = time.time()
    if stop_requested and stop_requested():
        raise RuntimeError("Graph processing stopped by the user")
    t = time.perf_counter()
    if stop_requested and stop_requested():
        raise RuntimeError("Graph processing stopped by the user")
    out["bfs"] = {s: bfs_sequential(adjacency, s) for s in sources}
    times["bfs"] = time.perf_counter() - t
    phase("bfs"); phase.t0 = time.time()

    t = time.perf_counter()
    out["pagerank"] = pagerank_sequential(adjacency, damping, max_iter, tol,
                                           stop_requested=stop_requested)
    times["pagerank"] = time.perf_counter() - t
    phase("pagerank"); phase.t0 = time.time()

    t = time.perf_counter()
    if stop_requested and stop_requested():
        raise RuntimeError("Graph processing stopped by the user")
    out["degree"] = np.array(degree_centrality_sequential(adjacency))
    times["degree"] = time.perf_counter() - t
    phase("degree")

    return dict(results=out, times=times, total_time=sum(times.values()),
                task_records=records)
