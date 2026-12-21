"""K-Means from scratch: sequential and multicore implementations.

(Member code - kept as written. The section at the bottom, "Integration helpers",
was added so the distributed mode uses the SAME math as the other two modes.)

This module is intentionally independent from Task 4. It does NOT generate,
load, or initialize data. Pass the dataset (X) and initial centers from
Task 4, or from any other source, to run_kmeans().

Dependencies: NumPy (standard library multiprocessing/time/os).
"""

import os
import time
import numpy as np
from multiprocessing import Pool


def make_chunks(n_items, chunk_size):
    """Return (start, end) index ranges covering the data exactly once."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    return [
        (start, min(start + chunk_size, n_items))
        for start in range(0, n_items, chunk_size)
    ]


def split_chunks(X, chunk_size):
    """Split X into chunks; the final chunk may be smaller."""
    return [X[start:end] for start, end in make_chunks(len(X), chunk_size)]


def assign_chunk(chunk, centers):
    """Assign points in one chunk to their nearest center.

    Returns:
        sums: sum of points assigned to each cluster
        counts: number of points assigned to each cluster
        sse: sum of squared distances to the assigned centers
    """
    k = len(centers)
    distances_squared = (
        (chunk ** 2).sum(axis=1)[:, None]
        - 2 * chunk @ centers.T
        + (centers ** 2).sum(axis=1)[None, :]
    )
    labels = distances_squared.argmin(axis=1)
    sse = distances_squared[np.arange(len(chunk)), labels].sum()

    sums = np.zeros_like(centers, dtype=float)
    counts = np.zeros(k, dtype=np.int64)
    for cluster_id in range(k):
        members = chunk[labels == cluster_id]
        if len(members):
            sums[cluster_id] = members.sum(axis=0)
            counts[cluster_id] = len(members)

    return sums, counts, float(sse)


def process_chunk(args):
    """Worker wrapper; records task ID, process ID, and start/end times."""
    task_id, chunk, centers = args
    start_time = time.time()
    sums, counts, sse = assign_chunk(chunk, centers)
    end_time = time.time()
    record = (task_id, os.getpid(), start_time, end_time)
    return task_id, sums, counts, sse, record


def run_kmeans(
    X,
    centers,
    mode="sequential",
    n_workers=1,
    chunk_size=10_000,
    max_iter=100,
    tol=1e-6,
    scheduling="dynamic",
    stop_requested=None,
):
    """Run K-Means using data and initial centers supplied by the caller.

    Args:
        X: NumPy-compatible 2D array of shape (n_samples, n_features).
        centers: Initial centers, shape (k, n_features).
        mode: "sequential" or "multicore".
        n_workers: Number of worker processes in multicore mode.
        chunk_size: Number of samples in each multicore task.
        max_iter: Maximum number of K-Means iterations.
        tol: Stop when the maximum absolute center movement is below tol.
        scheduling: "static" (Pool.map) or "dynamic" (imap_unordered).

    Returns a dictionary containing final centers, iteration count, SSE,
    elapsed time, and task_records for worker-timeline analysis.
    """
    X = np.asarray(X, dtype=float)
    centers = np.asarray(centers, dtype=float).copy()

    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D array")
    if centers.ndim != 2 or centers.shape[0] == 0:
        raise ValueError("centers must be a non-empty 2D array")
    if X.shape[1] != centers.shape[1]:
        raise ValueError("X and centers must have the same number of features")
    if not np.isfinite(X).all() or not np.isfinite(centers).all():
        raise ValueError("X and centers must contain only finite numeric values")
    if mode not in ("sequential", "multicore"):
        raise ValueError("mode must be 'sequential' or 'multicore'")
    if scheduling not in ("static", "dynamic"):
        raise ValueError("scheduling must be 'static' or 'dynamic'")
    if not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if tol < 0:
        raise ValueError("tol must be non-negative")
    if mode == "multicore":
        if not isinstance(n_workers, int) or n_workers < 1:
            raise ValueError("n_workers must be a positive integer")
        if not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")

    chunks = [X] if mode == "sequential" else split_chunks(X, chunk_size)
    records = []
    start_total = time.time()
    pool = Pool(processes=n_workers) if mode == "multicore" else None

    try:
        for iteration in range(1, max_iter + 1):
            if stop_requested is not None and stop_requested():
                raise RuntimeError("K-Means stopped by the user")
            tasks = [(task_id, chunk, centers) for task_id, chunk in enumerate(chunks)]

            if mode == "sequential":
                results = [process_chunk(task) for task in tasks]
            elif scheduling == "static":
                results = pool.map(process_chunk, tasks)
            else:
                results = list(pool.imap_unordered(process_chunk, tasks, chunksize=1))

            # Restore task order so aggregation is deterministic.
            results.sort(key=lambda result: result[0])
            records.extend(result[4] for result in results)

            total_sums = np.sum([result[1] for result in results], axis=0)
            total_counts = np.sum([result[2] for result in results], axis=0)
            sse = sum(result[3] for result in results)

            new_centers = centers.copy()
            nonempty = total_counts > 0
            new_centers[nonempty] = (
                total_sums[nonempty] / total_counts[nonempty, None]
            )

            shift = np.abs(new_centers - centers).max()
            centers = new_centers
            if shift < tol:
                break
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    return {
        "centers": centers,
        "iterations": iteration,
        "sse": float(sse),
        "total_time": time.time() - start_total,
        "task_records": records,
    }


# =====================================================================
# Integration helpers (added for Task 1 - distributed mode / integration)
# =====================================================================
def kmeans_task(chunk, shared):
    """One distributed task: K-Means step for points start..end-1.
    shared needs: points (the whole dataset), centers (current centers).
    Returns (sums, counts, sse) - exactly what assign_chunk returns."""
    s, e = chunk
    return assign_chunk(shared["points"][s:e], shared["centers"])


def kmeans_iterate(run_round, centers, max_iter=100, tol=1e-6, stop_requested=None):
    """The K-Means loop, independent of HOW a round is executed.

    run_round(centers) must return a list of (sums, counts, sse) - one per chunk.
    The distributed mode plugs in a fault-tolerant round here.
    Returns (centers, iterations, sse)."""
    centers = np.asarray(centers, dtype=float).copy()
    sse = 0.0
    for iteration in range(1, max_iter + 1):
        if stop_requested is not None and stop_requested():
            raise RuntimeError("K-Means stopped by the user")
        partials = run_round(centers)
        total_sums = np.sum([p[0] for p in partials], axis=0)
        total_counts = np.sum([p[1] for p in partials], axis=0)
        sse = float(sum(p[2] for p in partials))

        new_centers = centers.copy()
        nonempty = total_counts > 0
        new_centers[nonempty] = total_sums[nonempty] / total_counts[nonempty, None]

        shift = np.abs(new_centers - centers).max()
        centers = new_centers
        if shift < tol:
            break
    return centers, iteration, sse
