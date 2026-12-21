"""Load balancing (Task 4): give heavy chunks to the least-loaded worker."""


def chunk_costs(chunks, indptr):
    """Estimated cost of a graph chunk = number of edges inside it."""
    return [int(indptr[e] - indptr[s]) for s, e in chunks]


def balanced_plan(chunks, costs, n_workers):
    """Biggest chunk first, always given to the least-loaded worker.
    Same format as static_plan, so run_static() can execute it."""
    plan = [[] for _ in range(n_workers)]
    load = [0] * n_workers
    for i in sorted(range(len(chunks)), key=lambda i: costs[i], reverse=True):
        w = load.index(min(load))
        plan[w].append((i, chunks[i]))
        load[w] += costs[i]
    return plan


# ---------------------------------------------------------------------------
# Integration helpers: use the plan in the execution engines and measure the result
# ---------------------------------------------------------------------------
def kmeans_chunk_costs(chunks):
    """Estimated cost of a K-Means chunk = number of points in it (every point costs the
    same: one distance to each center)."""
    return [int(e - s) for s, e in chunks]


def plan_loads(plan, costs):
    """Planned cost per worker of a plan made by static_plan() / balanced_plan()."""
    return [sum(costs[task_id] for task_id, _ in items) for items in plan]


def record_cost(record, indptr=None):
    """Cost of ONE executed task, from its task record (needs record['chunk']).
    PageRank chunks cost their number of edges (same estimate as chunk_costs); every
    other task (K-Means points, BFS sources, degree nodes) costs its number of items."""
    chunk = record.get("chunk")
    if chunk is None:
        return 0
    s, e = chunk
    if record.get("name") == "pagerank" and indptr is not None:
        return int(indptr[e] - indptr[s])
    return int(e - s)


def worker_workloads(records, n_workers):
    """Workload ASSIGNED to each worker, from what actually ran (works for static, dynamic
    and balanced runs). records: monitor-ready dicts with worker, cost, start, end.
    Returns dict(tasks=[...], load=[...], busy=[...], load_imbalance=max/mean)."""
    tasks, load, busy = [0] * n_workers, [0] * n_workers, [0.0] * n_workers
    for r in records:
        w = r["worker"]
        if 0 <= w < n_workers:
            tasks[w] += 1
            load[w] += r.get("cost", 0)
            busy[w] += r["end"] - r["start"]
    mean = sum(load) / n_workers if n_workers else 0
    return dict(tasks=tasks, load=load, busy=[round(b, 6) for b in busy],
                load_imbalance=(max(load) / mean) if mean > 0 else 1.0)
