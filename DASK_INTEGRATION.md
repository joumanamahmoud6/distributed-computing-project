# Dask Integration

The project now has four execution modes: `sequential`, `multicore`, `distributed` (the original custom engine), and `dask`. The Dask mode is implemented in `execution/dask_engine.py` and does not replace or import the custom process-pipe coordinator as its execution mechanism.

## Installation

From the project root:

```bash
python -m pip install -r requirements.txt
```

The additional dependencies are `dask` and `distributed`, constrained to compatible major versions.

## Architecture

`DaskEngine` creates a configurable `LocalCluster` and `Client`, scatters read-only datasets to workers, submits one task per chunk, collects futures, and closes both client and cluster in a context manager. `threads_per_worker`, `processes`, `memory_limit`, and `max_retries` are configurable. Task functions call the existing `algorithms.kmeans.kmeans_task`, `algorithms.graph.bfs_task`, `pagerank_task`, and `degree_task` through the existing `run_one` timing wrapper; no alternate mathematical algorithm is introduced.

K-Means scatters the points once and sends only current centers with each iteration. Each worker returns partial sums, counts, and SSE; the existing `kmeans_iterate` helper performs the exact aggregation and convergence test. Graph execution reuses CSR arrays and runs BFS, PageRank, and Degree chunks. PageRank uses the existing synchronized `pagerank_iterate` loop, broadcasting updated ranks between rounds.

## Scheduling and load balancing

With `scheduling=static`, chunks are assigned to fixed worker addresses before submission. With `scheduling=dynamic`, all chunks are submitted without permanent worker pinning and Dask assigns work as workers become available. `load_balancing=True` orders estimated expensive chunks first using the existing graph edge and K-Means point cost estimators. Actual worker/task/load statistics are retained in `raw["monitor_records"]`, `worker_tasks`, and `worker_load`.

## Fault tolerance

Dask futures use configurable retries (`max_retries`, default 2). A `FailurePlan` can be passed for a process-isolated demonstration; the backend terminates the selected Dask worker, lets the scheduler reschedule lost work, and reports retry/resubmission information. This demonstrates recovery for retryable stateless chunk tasks; it does not claim that coordinator failures or every failure type are recoverable.

Example:

```bash
python main.py run --algorithm kmeans --mode dask --size 2000 --workers 2 --chunk 200
```

The GUI adapter also accepts `threads_per_worker`, `dask_processes`, and `dask_max_retries`. Dask events and progress are forwarded through the existing Qt worker signals, while the existing monitor and result pages continue to consume the common row/result dictionary.

## CLI examples

```bash
# One Dask K-Means run
python main.py run --algorithm kmeans --mode dask --size 10000 --workers 4 --chunk 1000

# Static scheduling with balancing
python main.py run --algorithm graph --mode dask --size 5000 --workers 4 \
  --chunk 250 --scheduling static --load-balancing

# Compare all four backends
python main.py compare --algorithm kmeans --size 10000 --workers 4 --no-charts
```

Results and task records are written to `results/` using the same CSV functions as the other modes.

## Tests

```bash
python -m pytest -q
```

`tests/test_dask.py` covers K-Means and Graph correctness against sequential execution, one and multiple workers, uneven chunks, both scheduling policies, monitoring records, and runner integration. The existing tests continue to cover the original engines and fault-tolerance implementation.
