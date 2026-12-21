"""Timing of tasks and the performance summary (from Task 4: run_one + finish).

run_one()   runs ONE chunk inside a worker and records when it started/ended.
summarize() turns all task records into: wall time, utilization, imbalance,
            busy time per worker, number of completed / failed tasks.
"""
import time
import numpy as np

from algorithms import TASKS


def run_one(task_id, chunk, shared, worker_id):
    """Run one chunk and time it (this runs inside the worker)."""
    start = time.time()
    try:
        result, ok = TASKS[shared["task"]](chunk, shared), True
    except Exception as error:                      # counted as a failed task
        result, ok = repr(error), False
    end = time.time()
    return dict(task=task_id, chunk=chunk, worker=worker_id, name=shared.get("task"),
                start=start, end=end, result=result, ok=ok)


def summarize(records, wall, n_workers, map_pids=False):
    """Clean the records (times start from 0) and compute the summary."""
    records.sort(key=lambda r: r["task"])
    if map_pids:                                    # process id -> 0, 1, 2 ...
        ids = {}
        for r in sorted(records, key=lambda r: r["start"]):
            r["worker"] = ids.setdefault(r["worker"], len(ids))
    t_zero = min(r["start"] for r in records)
    for r in records:
        r["start"] -= t_zero
        r["end"] -= t_zero

    busy = np.zeros(n_workers)
    for r in records:
        busy[r["worker"]] += r["end"] - r["start"]
    return dict(wall=wall,
                n_tasks=len(records),
                n_failed=sum(not r["ok"] for r in records),
                utilization=float(busy.sum() / (wall * n_workers)),      # 1.0 = nobody idle
                imbalance=float(busy.max() / max(busy.mean(), 1e-12)),   # 1.0 = perfect
                busy=busy.round(3).tolist())


def shift_records(records, offset):
    """Move task records on a common timeline (summarize() makes every round start at 0)."""
    for r in records:
        r["start"] += offset
        r["end"] += offset
    return records


def to_monitor_records(raw, chunks=None, name=None, indptr=None):
    """Turn the task records of ANY mode into one list of dicts for the Monitor:
      * K-Means multicore returns tuples (task, pid, start, end): converted, process ids
        become worker ids 0, 1, 2 ... (order of first start), chunk/name attached
      * the distributed mode returns per-round times (every round starts at 0): rounds are
        placed one after the other on a single timeline
    The input records are copied, never modified. Every output record has: task, worker,
    start, end, ok, duration, name, chunk, cost (+ round / recovered when present)."""
    from load_balancing.balancer import record_cost   # local import: no circular import
    out, pids = [], {}
    for r in raw:
        if isinstance(r, dict):
            rec = {k: v for k, v in r.items() if k not in ("result", "chunk_data")}
        else:
            task, worker, start, end = r
            rec = dict(task=task, worker=worker, start=start, end=end, ok=True)
            if chunks is not None and task < len(chunks):
                rec["chunk"] = chunks[task]
            if name:
                rec["name"] = name
            rec["_pid"] = True
        out.append(rec)
    for rec in sorted((x for x in out if x.pop("_pid", False)), key=lambda x: x["start"]):
        rec["worker"] = pids.setdefault(rec["worker"], len(pids))
    if any("round" in r for r in out):                 # distributed: one timeline for all rounds
        offset = 0.0
        for rnd in sorted({r["round"] for r in out if "round" in r}):
            group = [r for r in out if r.get("round") == rnd]
            for r in group:
                r["start"] += offset
                r["end"] += offset
            offset = max(r["end"] for r in group)
    t_zero = min((r["start"] for r in out), default=0.0)       # the timeline starts at 0
    for r in out:
        r["start"] -= t_zero
        r["end"] -= t_zero
        r.setdefault("ok", True)
        r["duration"] = r["end"] - r["start"]
        r["cost"] = record_cost(r, indptr)
    out.sort(key=lambda r: (r["start"], r["task"]))
    return out


def merge_summaries(summaries, extra=None):
    """Combine the summaries of several rounds (iterations) into one."""
    wall = sum(s["wall"] for s in summaries)
    out = dict(wall=wall,
               n_tasks=sum(s["n_tasks"] for s in summaries),
               n_failed=sum(s["n_failed"] for s in summaries),
               utilization=sum(s["utilization"] * s["wall"] for s in summaries) / max(wall, 1e-12),
               imbalance=float(np.mean([s["imbalance"] for s in summaries])),
               busy=summaries[-1]["busy"],
               rounds=len(summaries))
    if extra:
        out.update(extra)
    return out
