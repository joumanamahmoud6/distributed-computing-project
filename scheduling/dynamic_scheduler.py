"""Dynamic scheduling (Task 4): a free worker takes the next chunk."""
import os
import time
from multiprocessing import Pool

from monitoring.performance import run_one, summarize
from scheduling.worker_state import init_worker, full_shared


def dynamic_job(args):
    task_id, chunk, per_round = args
    return run_one(task_id, chunk, full_shared(per_round), os.getpid())


def run_dynamic(chunks, shared, n_workers, pool=None, per_round=None):
    """Returns (records, summary).
    shared    : big data, sent ONCE per worker (when a pool is created with it).
    per_round : small data that changes every round (centers, ranks, task name).
    pool      : a running Pool that was created with init_worker(shared) and is reused.
                If None, a temporary pool is created and closed here."""
    t0 = time.time()
    tasks = [(i, c, per_round) for i, c in enumerate(chunks)]
    if pool is not None:
        records = list(pool.imap_unordered(dynamic_job, tasks, chunksize=1))
    else:
        with Pool(n_workers, initializer=init_worker, initargs=(shared,)) as own_pool:
            records = list(own_pool.imap_unordered(dynamic_job, tasks, chunksize=1))
    return records, summarize(records, time.time() - t0, n_workers, map_pids=True)