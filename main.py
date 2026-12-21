"""Entry point of the project (integration of all modules).

    python main.py run        --algorithm kmeans --mode distributed --size 100000 --k 5 --workers 4
    python main.py compare    --algorithm kmeans --size 100000 --workers 4
    python main.py fault-demo --algorithm kmeans --workers 4

Always start the program from here (Windows needs the __main__ guard for multiprocessing).
"""
import argparse
import os

from execution.runner import (add_speedup, build_graph_input, build_kmeans_input,
                              run_experiment, same_results, save_rows, save_task_records)
from fault_tolerance.recovery import FailurePlan
from visualization.charts import save_experiment_charts, save_fault_timeline


def _build(args):
    if args.algorithm == "kmeans":
        return build_kmeans_input(args.size, args.k, args.seed, skewed=args.skewed,
                                  n_clusters=args.n_clusters, n_features=args.n_features,
                                  data_source=args.data_source, save_data=args.save_data)
    return build_graph_input(args.size, args.avg_degree, args.seed,
                             powerlaw=not args.random_graph, data_source=args.data_source,
                             save_data=args.save_data)


def _options(args):
    """The experiment options shared by every command (dataset + scheduling + balancing)."""
    return dict(size=args.size, k=args.k, n_workers=args.workers, chunk_size=args.chunk,
                seed=args.seed, scheduling=args.scheduling, avg_degree=args.avg_degree,
                load_balancing=args.load_balancing, data_source=args.data_source,
                save_data=args.save_data, n_clusters=args.n_clusters,
                n_features=args.n_features, skewed=args.skewed,
                powerlaw=not args.random_graph)


def _print_row(r):
    keys = ["algorithm", "mode", "size", "workers", "chunk_size", "scheduling",
            "load_balancing", "time", "iterations", "quality_sse", "tasks_completed",
            "tasks_failed", "tasks_pending", "utilization", "worker_failures", "rescheduled"]
    print("  " + " | ".join(f"{k}={round(r[k], 4) if isinstance(r.get(k), float) else r.get(k)}"
                            for k in keys if r.get(k) is not None))


def cmd_run(args):
    row = run_experiment(args.algorithm, args.mode, **_options(args))
    _print_row(row)
    print(f"  worker_times={row['worker_times']} worker_load={row['worker_load']} "
          f"workers_active={row['workers_active']} dataset={row['dataset_id']} "
          f"({row['dataset_source']})")
    print("saved:", save_rows([row], f"run_{args.algorithm}_{args.mode}_{args.size}.csv"))
    print("saved:", save_task_records(row, f"tasks_{args.algorithm}_{args.mode}_{args.size}.csv"))


def cmd_compare(args):
    data = _build(args)
    rows = []
    for mode in ("sequential", "multicore", "distributed", "dask"):
        print(f"running {mode} ...")
        rows.append(run_experiment(args.algorithm, mode, data=data, **_options(args)))
    add_speedup(rows)
    print(f"\n{'mode':<12}{'time (s)':>10}{'speedup':>10}{'efficiency':>12}{'same result':>13}")
    for r in rows:
        print(f"{r['mode']:<12}{r['time']:>10.3f}{r['speedup']:>10.2f}{r['efficiency']:>12.2f}"
              f"{str(same_results(args.algorithm, rows[0], r)):>13}")
    print("\nsaved:", save_rows(rows, f"compare_{args.algorithm}_{args.size}.csv"))
    if not args.no_charts:
        for path in save_experiment_charts(rows, prefix="compare_"):
            print("saved:", path)


def cmd_fault_demo(args):
    """Kill a worker while the distributed computation runs and show the recovery."""
    data = _build(args)
    print("1) normal distributed run (no failure)")
    ok = run_experiment(args.algorithm, "distributed", data=data, **_options(args))
    _print_row(ok)

    print(f"\n2) same run, worker {args.kill_worker} is killed after {args.kill_after} tasks")
    plan = FailurePlan(worker=args.kill_worker, after_tasks=args.kill_after)
    bad = run_experiment(args.algorithm, "distributed", data=data, failure_plan=plan,
                         event_callback=lambda e: print("   event:", e), **_options(args))
    _print_row(bad)
    print("\nrecovery report:\n" + bad["raw"]["recovery"]["text"])
    print("\nsame result as the run without failure:", same_results(args.algorithm, ok, bad))
    print("saved:", save_rows([ok, bad], f"fault_demo_{args.algorithm}.csv"))
    img = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results",
                       f"fault_demo_{args.algorithm}.png")
    print("saved:", save_fault_timeline(bad["raw"]["task_records"], args.workers, img))


def main():
    p = argparse.ArgumentParser(description="Distributed computing project")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("run", cmd_run), ("compare", cmd_compare), ("fault-demo", cmd_fault_demo)):
        s = sub.add_parser(name)
        s.set_defaults(fn=fn)
        s.add_argument("--algorithm", choices=["kmeans", "graph"], default="kmeans")
        s.add_argument("--size", type=int, default=100_000, help="points (kmeans) or nodes (graph)")
        s.add_argument("--k", type=int, default=5)
        s.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
        s.add_argument("--chunk", type=int, default=10_000)
        s.add_argument("--seed", type=int, default=42)
        s.add_argument("--avg-degree", type=int, default=10)
        s.add_argument("--scheduling", choices=["static", "dynamic"], default="dynamic",
                       help="multicore scheduling (the distributed mode is always dynamic)")
        s.add_argument("--load-balancing", action="store_true",
                       help="distribute chunks with balanced_plan() (multicore) / "
                            "heaviest-first (distributed)")
        s.add_argument("--data-source", choices=["auto", "saved", "generate"], default="auto",
                       help="auto = saved dataset if it exists, otherwise generate")
        s.add_argument("--save-data", action="store_true",
                       help="save a newly generated dataset in datasets/")
        s.add_argument("--n-clusters", type=int, default=3, help="K-Means data: clusters")
        s.add_argument("--n-features", type=int, default=2, help="K-Means data: dimensions")
        s.add_argument("--skewed", action="store_true", help="K-Means data: uneven clusters")
        s.add_argument("--random-graph", action="store_true",
                       help="Graph data: uniform random graph instead of power-law")
        if name == "compare":
            s.add_argument("--no-charts", action="store_true", help="do not save the charts")
        if name == "run":
            s.add_argument("--mode", choices=["sequential", "multicore", "distributed", "dask"],
                           default="distributed")
        if name == "fault-demo":
            s.add_argument("--kill-worker", type=int, default=0)
            s.add_argument("--kill-after", type=int, default=5)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
