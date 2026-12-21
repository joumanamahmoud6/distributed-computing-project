"""Static scheduling (Task 4): the plan is fixed BEFORE the start.
plan = one list per worker, each item is (task_id, chunk)."""
import os
import time
from multiprocessing import Pool

from monitoring.performance import run_one, summarize
from scheduling.worker_state import init_worker, full_shared


def static_plan(chunks, n_workers):
    # worker 0 gets the first block of chunks, worker 1 the next block, ...
    per_worker = -(-len(chunks) // n_workers)             # round up
    return [[(i, chunks[i]) for i in range(w * per_worker, min((w + 1) * per_worker, len(chunks)))]
            for w in range(n_workers)]


def static_worker(args):
    items, per_round = args
    shared = full_shared(per_round)
    return [run_one(task_id, chunk, shared, os.getpid()) for task_id, chunk in items]


def run_static(plan, shared, pool=None, per_round=None):
    """Returns (records, summary).
    shared    : big data, sent ONCE per worker (when a pool is created with it).
    per_round : small data that changes every round (centers, ranks, task name).
    pool      : a running Pool that was created with init_worker(shared) and is reused.
                If None, a temporary pool is created and closed here."""
    t0 = time.time()
    tasks = [(items, per_round) for items in plan]
    if pool is not None:
        parts = pool.map(static_worker, tasks, chunksize=1)
    else:
        with Pool(max(1, len(plan)), initializer=init_worker, initargs=(shared,)) as own_pool:
            parts = own_pool.map(static_worker, tasks, chunksize=1)
    records = [r for part in parts for r in part]
    return records, summarize(records, time.time() - t0, len(plan), map_pids=True)
