# Where each group member's code lives

| Member / task | Original file | Now lives in |
|---|---|---|
| **K-Means** (sequential + multicore) | `kmeans_core_standalone.py` | `algorithms/kmeans.py` (unchanged + "Integration helpers" at the bottom). Called from `execution/sequential.py` and `execution/multiprocessing.py` |
| **Graph** - algorithms (BFS, PageRank, Degree) | `graph_processing_no_dask.ipynb` | `algorithms/graph.py` (PART 1, unchanged) |
| **Graph** - multiprocessing versions | same notebook | `execution/multiprocessing.py` (`multiprocess` -> `multiprocessing`, BFS queue -> `deque`) |
| **Task 4** - data generation, save/load, chunks | `task4_v3_fixed.ipynb` Part 1 | `datasets/generators.py` |
| **Task 4** - chunk tasks (pagerank/bfs/degree) | `task4_workers2.py` | `algorithms/graph.py` (PART 2) |
| **Task 4** - run_one + summary (utilization, imbalance) | `task4_workers2.py` | `monitoring/performance.py` |
| **Task 4** - static scheduling | `task4_workers2.py` | `scheduling/static_scheduler.py` |
| **Task 4** - dynamic scheduling | `task4_workers2.py` | `scheduling/dynamic_scheduler.py` |
| **Task 4** - load balancing (`chunk_costs`, `balanced_plan`) | notebook Part 2 | `load_balancing/balancer.py` |
| **Task 4** - timeline + chunk-size plots | notebook Part 2 | `visualization/charts.py` |
| **Task 1 (you)** - distributed mode + fault tolerance + integration | - | `execution/distributed.py`, `fault_tolerance/recovery.py`, `execution/runner.py`, `main.py`, `tests/test_fault_tolerance.py` |

Task 4 notebook: change `from task4_workers import run_static, run_dynamic, combine_pagerank` to

    from scheduling import run_static, run_dynamic, static_plan
    from load_balancing import balanced_plan, chunk_costs
    from algorithms.graph import combine_pagerank, edges_to_csr
    from datasets.generators import make_chunks, load_graph, load_kmeans

Copy `dis fixed/data/*` into `datasets/` (the loaders read from there).

## NOT in the files we received (someone still owes these)
Monte Carlo (Problem 3) - GUI (`gui/dashboard.py`) - CPU/RAM monitor (psutil) -
speedup / efficiency / scalability / memory charts - CSV/PDF report export - final report.
`execution/runner.py` has a TODO showing where Monte Carlo plugs in.

## Run
    python main.py compare    --algorithm kmeans --size 100000 --workers 4
    python main.py fault-demo --algorithm kmeans --workers 4 --kill-worker 1 --kill-after 6
    python main.py run        --algorithm graph --mode multicore --scheduling static --chunk 2000
    python main.py run        --algorithm kmeans --mode multicore --load-balancing --data-source saved
    python main.py compare    --algorithm graph --size 20000 --load-balancing   # CSV + charts in results/
    python -m pytest -q
