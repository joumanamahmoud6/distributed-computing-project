"""Mode 2 - Multi-core processing (Python multiprocessing, one machine).

NOTE: this file is called multiprocessing.py (as in the project structure), so never
run it directly with python execution/multiprocessing.py - the folder would shadow
the standard library module. Always start the program from main.py.

Changes compared to the old version:
  * ONE process pool per run (not one per round / iteration). The pool is created once
    and passed to the schedulers: run_static(..., pool=pool), run_dynamic(..., pool=pool).
  * The legacy graph code sends the graph to each worker ONCE (pool initializer),
    not inside every task.
  * A failed round is still saved in the records before the error is raised.
"""
import math
import time
import multiprocessing as mp          # the standard library (absolute import)
from collections import deque
import numpy as np

from algorithms.kmeans import run_kmeans, kmeans_iterate
from algorithms.graph import split_into_chunks, pagerank_iterate, adjacency_to_csr
from datasets.generators import make_chunks
from load_balancing.balancer import balanced_plan, chunk_costs, kmeans_chunk_costs, record_cost
from monitoring.performance import merge_summaries, shift_records
from scheduling.dynamic_scheduler import run_dynamic
from scheduling.static_scheduler import run_static, static_plan
from scheduling.worker_state import init_worker


# ------------------------------------------------- scheduling / load balancing
def run_scheduled_round(chunks, shared, n_workers, scheduling="dynamic", costs=None,
                        pool=None, per_round=None):
    """Run ONE round of chunk tasks with the existing schedulers. Returns (records, summary).
      costs given        -> load balancing: balanced_plan() decides which worker gets which chunk
      scheduling static  -> static_plan(): consecutive blocks of chunks, fixed before the start
      scheduling dynamic -> a free worker takes the next chunk (run_dynamic)
    shared: big data, sent once per worker (the pool must be created with init_worker(shared)).
    per_round: small data that changes every round (centers, ranks, "task").
    pool: an already running mp.Pool that is reused.
    The task name ("task") must be in shared or in per_round."""
    if costs is not None:
        return run_static(balanced_plan(chunks, costs, n_workers), shared, pool=pool, per_round=per_round)
    if scheduling == "static":
        return run_static(static_plan(chunks, n_workers), shared, pool=pool, per_round=per_round)
    if scheduling == "dynamic":
        return run_dynamic(chunks, shared, n_workers, pool=pool, per_round=per_round)
    raise ValueError("scheduling must be 'static' or 'dynamic'")


def _check_round(records, what):
    failed = [r for r in records if not r["ok"]]
    if failed:
        raise RuntimeError(f"{len(failed)} {what} task(s) failed, e.g. task {failed[0]['task']}: "
                           f"{failed[0]['result']}")


# ---------------------------------------------------------------- K-Means
def run_kmeans_multicore(X, centers, n_workers=4, chunk_size=10_000,
                         max_iter=100, tol=1e-6, scheduling="dynamic",
                         load_balancing=False, monitor=None, stop_requested=None):
    """K-Means with a process pool.
    scheduling = 'static' or 'dynamic'.
    load_balancing = True: chunks are distributed with balanced_plan() and run with the
    static scheduler. monitor: optional Monitor told about pending / finished tasks."""
    if not load_balancing:
        return run_kmeans(X, centers, mode="multicore", n_workers=n_workers,
                          chunk_size=chunk_size, max_iter=max_iter, tol=tol,
                          scheduling=scheduling, stop_requested=stop_requested)

    X = np.asarray(X, dtype=float)
    centers = np.asarray(centers, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] != centers.shape[1]:
        raise ValueError("X must be a non-empty 2D array with the same features as centers")
    if not isinstance(n_workers, int) or n_workers < 1:
        raise ValueError("n_workers must be a positive integer")
    chunks = make_chunks(len(X), chunk_size)            # the last chunk may be smaller
    costs = kmeans_chunk_costs(chunks)
    big = dict(points=X, task="kmeans")                 # sent once per worker
    records, summaries, offset = [], [], 0.0
    t0 = time.time()

    def run_round(c):
        nonlocal offset
        if monitor is not None:
            monitor.task_submitted(len(chunks))
        recs, summ = run_scheduled_round(chunks, big, n_workers, costs=costs,
                                         pool=pool, per_round=dict(centers=c))
        shift_records(recs, offset)
        offset += summ["wall"]
        for r in recs:
            r["cost"] = record_cost(r)
        if monitor is not None:
            monitor.add_records(recs)
        records.extend(recs)              # saved before the check, so a failed round is kept
        summaries.append(summ)
        _check_round(recs, "K-Means")
        return [r["result"] for r in recs]

    with mp.Pool(n_workers, initializer=init_worker, initargs=(big,)) as pool:   # ONE pool
        final_centers, iterations, sse = kmeans_iterate(run_round, centers, max_iter, tol,
                                                        stop_requested=stop_requested)
    return dict(centers=final_centers, iterations=iterations, sse=float(sse),
                total_time=time.time() - t0, task_records=records,
                summary=merge_summaries(summaries), scheduling="balanced")


# ------------------------------------------------------------------ Graph (legacy pool code)
# The graph is sent to every worker once (initializer) and kept in a module variable,
# so the tasks only carry the small data that changes (chunks, ranks).
_graph = None


def _init_graph(graph):
    global _graph
    _graph = graph


def bfs_worker(sources):
    result = {}
    for s in sources:
        dist = [-1] * len(_graph)
        dist[s] = 0
        queue = deque([s])
        while queue:
            u = queue.popleft()
            for v in _graph[u]:
                if dist[v] == -1:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        result[s] = dist
    return result


def pagerank_worker(args):
    ranks, nodes, damping = args
    partial = np.zeros(len(_graph))
    for u in nodes:
        if _graph[u]:
            share = damping * ranks[u] / len(_graph[u])
            for v in _graph[u]:
                partial[v] += share
    return partial


def degree_worker(nodes):
    n = len(_graph)
    return [(u, len(_graph[u]) / (n - 1) if n > 1 else 0) for u in nodes]


def _run_graph_pools(adjacency, sources, n_workers, chunk_size, damping, max_iter, tol):
    """BFS + PageRank + Degree with ONE pool (pool.map, no schedulers)."""
    n = len(adjacency)
    sources = list(sources)
    bfs_chunks = split_into_chunks(sources, max(1, -(-len(sources) // n_workers)))
    node_chunks = split_into_chunks(list(range(n)), chunk_size)
    times, out = {}, {}

    with mp.Pool(n_workers, initializer=_init_graph, initargs=(adjacency,)) as pool:
        t = time.perf_counter()
        out["bfs"] = {}
        for part in pool.map(bfs_worker, bfs_chunks):
            out["bfs"].update(part)
        times["bfs"] = time.perf_counter() - t

        t = time.perf_counter()
        ranks = np.ones(n) / n if n else np.array([])
        dangling = np.array([len(a) == 0 for a in adjacency], dtype=bool)   # computed once
        for _ in range(max_iter if n else 0):
            parts = pool.map(pagerank_worker, [(ranks, c, damping) for c in node_chunks])
            new = np.full(n, (1 - damping) / n) + damping * ranks[dangling].sum() / n
            new += sum(parts)
            done = np.abs(new - ranks).sum() < tol
            ranks = new
            if done:
                break
        out["pagerank"] = ranks
        times["pagerank"] = time.perf_counter() - t

        t = time.perf_counter()
        degree = np.zeros(n)
        for part in pool.map(degree_worker, node_chunks):
            for u, value in part:
                degree[u] = value
        out["degree"] = degree
        times["degree"] = time.perf_counter() - t

    return dict(results=out, times=times, total_time=sum(times.values()))


# ------------------------------------------------------------------ Graph (main entry)
def run_graph_multicore(adjacency, sources, n_workers=4, chunk_size=1000,
                        damping=0.85, max_iter=100, tol=1e-6,
                        scheduling=None, load_balancing=False,
                        indptr=None, indices=None, monitor=None, stop_requested=None):
    """BFS + PageRank + Degree Centrality with process pools.

    scheduling=None and load_balancing=False -> the legacy pool code (pool.map).
    Otherwise the work runs through the project's schedulers on the CSR graph, with ONE
    pool shared by all rounds. Pass indptr/indices to avoid converting the adjacency lists."""
    if scheduling is None and not load_balancing:
        return _run_graph_pools(adjacency, sources, n_workers, chunk_size,
                                damping, max_iter, tol)
    if scheduling is None:
        scheduling = "static"
    if indptr is None:
        indptr, indices = adjacency_to_csr(adjacency)
    n = len(indptr) - 1
    sources = list(sources)
    shared = dict(indptr=indptr, indices=indices, sources=sources, damping=damping)
    node_chunks = make_chunks(n, chunk_size)
    bfs_chunks = make_chunks(len(sources), max(1, math.ceil(len(sources) / n_workers)))
    node_costs = chunk_costs(node_chunks, indptr) if load_balancing else None
    bfs_costs = [e - s for s, e in bfs_chunks] if load_balancing else None
    times, out, all_records, summaries = {}, {}, [], []
    clock = [0.0]                                      # end of the previous round

    def check_stop():
        if stop_requested and stop_requested():
            raise RuntimeError("Graph processing stopped by the user")

    def run_round(chunks, task, costs, **extra):
        check_stop()
        if monitor is not None:
            monitor.task_submitted(len(chunks))
        recs, summ = run_scheduled_round(chunks, shared, n_workers, scheduling, costs,
                                         pool=pool, per_round={"task": task, **extra})
        shift_records(recs, clock[0])
        clock[0] += summ["wall"]
        for r in recs:
            r["cost"] = record_cost(r, indptr)
        if monitor is not None:
            monitor.add_records(recs)
        all_records.extend(recs)          # saved before the check, so a failed round is kept
        summaries.append(summ)
        _check_round(recs, task)
        return recs

    with mp.Pool(n_workers, initializer=init_worker, initargs=(shared,)) as pool:   # ONE pool
        t = time.perf_counter()
        recs = run_round(bfs_chunks, "bfs", bfs_costs)
        out["bfs"] = {src: d for r in recs for src, d in r["result"].items()}
        times["bfs"] = time.perf_counter() - t

        t = time.perf_counter()
        if n:
            ranks, iterations = pagerank_iterate(
                lambda ranks: [r["result"] for r in
                               run_round(node_chunks, "pagerank", node_costs, ranks=ranks)],
                indptr, damping, max_iter, tol, stop_requested=stop_requested)
        else:
            ranks, iterations = np.array([]), 0
        out["pagerank"] = ranks
        times["pagerank"] = time.perf_counter() - t

        t = time.perf_counter()
        degree = np.zeros(n)
        for r in run_round(node_chunks, "degree", node_costs):
            for node, value in r["result"]:
                degree[node] = value
        out["degree"] = degree
        times["degree"] = time.perf_counter() - t

    return dict(results=out, times=times, total_time=sum(times.values()),
                task_records=all_records, summary=merge_summaries(summaries),
                pagerank_iterations=iterations,
                scheduling="balanced" if load_balancing else scheduling)