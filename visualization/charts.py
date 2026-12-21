"""Charts (Task 4 plots ported + fault-tolerance timeline).

The other charts of the project (speedup, efficiency, scalability, memory ...) belong
to the visualization member - add them in this file.
"""
import matplotlib
matplotlib.use("Agg")                       # draw to files; the GUI can switch the backend
import matplotlib.pyplot as plt


def plot_timeline(records, title, ax, n_workers=None):
    """One bar per task on its worker's row (Task 4). Tasks that were recovered after a
    worker failure are drawn with a thick red edge."""
    colors = plt.get_cmap("tab20")
    for r in records:
        recovered = r.get("recovered", False)
        ax.barh(r["worker"], r["end"] - r["start"], left=r["start"],
                color=colors(r["task"] % 20),
                edgecolor="red" if recovered else "white",
                linewidth=2 if recovered else 0.3)
    ax.set_title(title)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("worker")
    if n_workers:
        ax.set_yticks(range(n_workers))


def plot_chunk_study(chunk_table, ax_time, ax_util):
    """Effect of chunk size on total time and worker utilization (Task 4, experiment 3).
    chunk_table: DataFrame with chunk_size, wall, utilization."""
    ax_time.plot(chunk_table["chunk_size"], chunk_table["wall"], marker="o")
    ax_time.set_xscale("log"); ax_time.set_xlabel("chunk size"); ax_time.set_ylabel("total time (s)")
    ax_time.set_title("Effect of chunk size on total time")
    ax_util.plot(chunk_table["chunk_size"], chunk_table["utilization"], marker="o", color="tab:orange")
    ax_util.set_xscale("log"); ax_util.set_xlabel("chunk size"); ax_util.set_ylabel("worker utilization")
    ax_util.set_title("Worker utilization")


def save_fault_timeline(records, n_workers, path, title="Distributed run with a worker failure"):
    """Timeline of the round in which a failure happened (recovered tasks = red edge)."""
    rounds = {r.get("round") for r in records if r.get("recovered")}
    rnd = min(rounds) if rounds else records[-1].get("round")
    recs = [r for r in records if r.get("round") == rnd]
    fig, ax = plt.subplots(figsize=(10, 3.5))
    plot_timeline(recs, f"{title} (round {rnd}; red edge = recovered task)", ax, n_workers)
    if isinstance(fig, Figure):
        fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path

# ---------------------------------------------------------------------------
# Task 5 monitoring charts
# ---------------------------------------------------------------------------
import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure
from monitoring import normalize_record, worker_utilization

MODES = ["sequential", "multicore", "distributed", "dask"]
PARALLEL_MODES = ["multicore", "distributed", "dask"]
COLORS = {"sequential": "tab:gray", "multicore": "tab:blue",
          "distributed": "tab:orange", "dask": "tab:green"}


def _empty(fig, ax, text="No data yet"):
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes)
    ax.set_axis_off()
    return fig

def _filter_results(df, algorithm=None,
                    dataset_id=None, config_id=None,
                    scheduling=None):

    df = df.copy()
    if "dataset_size" not in df and "size" in df:
        df["dataset_size"] = df["size"]
    if "n_workers" not in df and "workers" in df:
        df["n_workers"] = df["workers"]

    if algorithm is not None and "algorithm" in df:
        df = df[df["algorithm"] == algorithm]

    if dataset_id is not None and "dataset_id" in df:
        df = df[df["dataset_id"] == dataset_id]

    if config_id is not None and "config_id" in df:
        df = df[df["config_id"] == config_id]

    if scheduling is not None and "scheduling" in df:
        df = df[
            (df["mode"] == "sequential") |
            (df["scheduling"] == scheduling)  ]
    return df

def _mixed_results(df):
    mixed = False
    if "algorithm" in df:
        mixed = mixed or df["algorithm"].nunique(dropna=False) > 1
    if "config_id" in df:
        mixed = mixed or df["config_id"].nunique(dropna=False) > 1
    if "dataset_size" in df and "dataset_id" in df:
        mixed = mixed or df.groupby("dataset_size")["dataset_id"].nunique(
            dropna=False).gt(1).any()
    return mixed
    
# ---------------------------------------------------------------
# Chart 1 - execution time of the three modes
# ---------------------------------------------------------------
def plot_execution_time(df, n_workers=None,
                        algorithm=None, dataset_id=None,
                        config_id=None, scheduling=None,
                        chunk_size=None, figure=None):

    fig = figure if figure is not None else Figure(figsize=(7, 4))
    ax = fig.subplots()

    df = _filter_results(df, algorithm, dataset_id, config_id, scheduling)
    if n_workers is not None:
        df = df[
            (df["mode"] == "sequential") |
            (df["n_workers"] == n_workers)  ]
    if chunk_size is not None:
        df = df[
            (df["mode"] == "sequential") |
            (df["chunk_size"] == chunk_size) ]
    # Avoid errors after filtering
    if df.empty:
        return _empty(fig, ax)
    if _mixed_results(df):
        return _empty( fig, ax, "Select one algorithm and configuration" )
    df = df[(df["time"] > 0) & np.isfinite(df["time"])]
    if df.empty:
        return _empty(fig, ax, "No positive execution times")
    labels, values, colors = [], [], []
    for size in sorted(df["dataset_size"].unique()):
        for mode in MODES:
            m = df[(df["mode"] == mode) & (df["dataset_size"] == size)]
            if m.empty:
                continue
            labels.append(f"{mode} | {size:,}")
            values.append(m["time"].min())
            colors.append(COLORS[mode])
    y = np.arange(len(values))
    ax.scatter(values, y, c=colors, s=65, zorder=3)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    if max(values) / min(values) >= 20:
        ax.set_xscale("log")
        ax.set_xlabel("Execution time (s, log scale) - lower is better")
    else:
        ax.set_xlabel("Execution time (s) - lower is better")
    ax.margins(x=0.25, y=0.25)
    for v, yy in zip(values, y):
        ax.annotate(f"{v:.4g} s", (v, yy), xytext=(7, 0),
                    textcoords="offset points", va="center", fontsize=9)
    ax.grid(axis="x", alpha=0.25)
    ax.set_title(f"{df['algorithm'].iloc[0]} - Best observed execution time")
    if isinstance(fig, Figure):
        fig.tight_layout()
    return fig


# ---------------------------------------------------------------
# Chart 2 - speedup and efficiency against the number of workers
# ---------------------------------------------------------------
def plot_speedup_efficiency(df, dataset_size, chunk_size=None ,  algorithm=None, dataset_id=None,
    config_id=None, scheduling=None, figure=None):
    fig = figure if figure is not None else Figure(figsize=(9, 4))
    ax1, ax2 = fig.subplots(1, 2)
    df = _filter_results(df, algorithm, dataset_id,config_id, scheduling )
    d = df[
    (df["dataset_size"] == dataset_size) &
    (df["mode"].isin(PARALLEL_MODES))]

    if chunk_size is not None:
      d = d[d["chunk_size"] == chunk_size]

    if d.empty:
      ax2.set_axis_off()
      return _empty(fig, ax1)

    if _mixed_results(d):
      ax2.set_axis_off()
      return _empty(
        fig, ax1,
        "Select one algorithm and configuration" )

# Speedup requires a valid sequential baseline
    d = d.dropna(subset=["speedup", "efficiency"])

    if d.empty:
      ax2.set_axis_off()
      return _empty(
        fig, ax1,
        "No valid sequential baseline" )

    for mode in PARALLEL_MODES:
        m = d[d["mode"] == mode]
        if m.empty:
            continue
        # if several chunk sizes / schedulings exist, keep the best run per worker count
        m = m.groupby("n_workers")[["speedup", "efficiency"]].max().reset_index()
        ax1.plot(m["n_workers"], m["speedup"], marker="o", label=mode, color=COLORS[mode])
        ax2.plot(m["n_workers"], m["efficiency"], marker="o", label=mode, color=COLORS[mode])

    workers = sorted(d["n_workers"].unique())
    ax1.plot(workers, workers, "k--", marker="x", label="ideal")
    ax2.axhline(1.0, color="k", linestyle="--", label="ideal")
    for ax, metric, ideal in [(ax1, "speedup", max(workers)), (ax2, "efficiency", 1.0)]:
        vals = d[metric]
        if (vals > 0).all() and max(vals.max(), ideal) / min(vals.min(), ideal) >= 20:
            ax.set_yscale("log")
            ax.set_ylabel("Log scale")
        ax.grid(alpha=0.2)
    ax1.set_title("Speedup  S(n) = T(1) / T(n)")
    ax2.set_title("Efficiency  E(n) = S(n) / n")
    for ax in (ax1, ax2):
        ax.set_xlabel("number of workers")
        ax.set_xticks(workers)
        ax.legend()
    name = d["algorithm"].iloc[0]
    fig.suptitle(f"{name} - Best speedup and efficiency " f"({dataset_size:,} items)")
    if isinstance(fig, Figure):
        fig.tight_layout()
    return fig


# ---------------------------------------------------------------
# Chart 3 - effect of chunk size on total execution time
# ---------------------------------------------------------------
def plot_chunk_size(df, dataset_size, n_workers=None,algorithm=None, dataset_id=None,
    config_id=None, scheduling=None, figure=None):
    fig = figure if figure is not None else Figure(figsize=(7, 4))
    ax = fig.subplots()
    df = _filter_results( df, algorithm, dataset_id, config_id, scheduling)
    d = df[
    (df["dataset_size"] == dataset_size) &
    (df["chunk_size"].notna()) &
    (df["mode"].isin(PARALLEL_MODES)) ]

    if n_workers is not None:
      d = d[d["n_workers"] == n_workers]
    if d.empty:
      return _empty(fig, ax)
    if _mixed_results(d):
      return _empty(
        fig, ax,
        "Select one algorithm and configuration" )

    for mode in PARALLEL_MODES:
        m = d[d["mode"] == mode]
        if m.empty:
            continue
        m = m.groupby("chunk_size")["time"].min().reset_index()
        ax.plot(m["chunk_size"], m["time"], marker="o", label=mode, color=COLORS[mode])
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.xaxis.set_major_locator(FixedLocator(sorted(d["chunk_size"].unique())))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_minor_locator(NullLocator())
    if d["chunk_size"].nunique() == 1:
        ax.text(0.02, 0.95, "Run more chunk sizes to measure a trend", transform=ax.transAxes, va="top", fontsize=9)
    ax.set_xlabel("chunk size")
    t = d["time"].dropna()
    if len(t) and (t > 0).all() and t.max() / t.min() >= 20:
        ax.set_yscale("log")
    ax.set_ylabel("total execution time (s)")
    ax.set_title(f"Effect of chunk size ({dataset_size:,} items)")
    ax.legend()
    if isinstance(fig, Figure):
        fig.tight_layout()
    return fig


# ---------------------------------------------------------------
# Chart 4 - worker timeline: which worker ran which task and when
# ---------------------------------------------------------------
def plot_worker_timeline(
    records,
    title="Worker timeline",
    last_n=None,
    n_workers=None,
    total_time=None
):

    fig = Figure(figsize=(10, 4))
    ax = fig.subplots()

    recs = sorted(
        (normalize_record(r) for r in records),
        key=lambda r: r["start"]
    )

    if last_n:
        recs = recs[-last_n:]

        # Use the selected tasks' time span
        total_time = None

    if not recs:
        return _empty(fig, ax)

    t0 = min(r["start"] for r in recs)

    rows = {}

    for r in recs:
        rows.setdefault(r["worker"], len(rows))

    colors = colormaps["tab20"]
    task_colors = {}
    safe_indices = [i for i in range(20) if i not in (6, 7)]

    for r in recs:

        duration = r["end"] - r["start"]

        task_index = task_colors.setdefault(
            r["task"], len(task_colors)
        )

        color = (
            "tab:red" if not r["ok"]
            else colors(safe_indices[task_index % len(safe_indices)])
        )

        ax.barh(
            rows[r["worker"]],
            duration,
            left=r["start"] - t0,
            color=color,
            edgecolor="white",
            linewidth=0.3
        )

    # Fall back to observed workers if not provided
    estimated = n_workers is None

    if n_workers is None:
        n_workers = len(rows)

    utilization = worker_utilization(
        recs,
        n_workers,
        total_time
    )

    ax.set_yticks(range(n_workers))

    labels = [
        f"worker {i}"
        for i in range(len(rows))
    ]

    labels += ["idle / unobserved"] * (
        n_workers - len(rows)
    )

    ax.set_yticklabels(labels)

    ax.set_ylim(-0.5, n_workers - 0.5)
    ax.set_xlabel("Time (s)")

    metric = ("Observed-worker utilization" if estimated else "Worker utilization")
    metric += " (task span)" if total_time is None else " (run time)"
    if total_time is not None:
        ax.set_xlim(0, total_time)

    ax.set_title(
        f"{title}\n"
        f"{metric}: {utilization:.0%}; "
        f"red = failed task"
    )

    if isinstance(fig, Figure):
        fig.tight_layout()

    return fig


# ---------------------------------------------------------------
# Additional Task 5 comparison charts
# ---------------------------------------------------------------
def _comparison_frame(df, algorithm=None):
    """Return a copy with optional algorithm filtering and safe numeric columns."""
    return _filter_results(df, algorithm=algorithm)


def plot_scalability(df, algorithm=None, metric="time", figure=None):
    """Plot execution metric against worker count for each execution mode."""
    fig = figure if figure is not None else Figure(figsize=(7, 4))
    ax = fig.subplots()
    d = _comparison_frame(df, algorithm)
    if d.empty or "workers" not in d or metric not in d:
        return _empty(fig, ax)
    for mode in MODES:
        m = d[d["mode"] == mode]
        if m.empty:
            continue
        m = m.groupby("workers", as_index=False)[metric].min().sort_values("workers")
        ax.plot(m["workers"], m[metric], marker="o", label=mode, color=COLORS[mode])
    ax.set_xlabel("Number of workers")
    ax.set_ylabel("Execution time (s)" if metric == "time" else metric.replace("_", " ").title())
    ax.set_xticks(sorted(d["workers"].dropna().unique()))
    if d[d["mode"] != "sequential"]["workers"].nunique() <= 1:
        ax.text(0.02, 0.96, "Run more worker counts to measure a trend", transform=ax.transAxes, va="top", fontsize=9)
    vals = d[metric].dropna()
    if metric == "time" and len(vals) and (vals > 0).all() and vals.max() / vals.min() >= 20:
        ax.set_yscale("log")
        ax.set_ylabel("Execution time (s, log scale)")
    ax.set_title("Scalability")
    ax.legend(loc="lower right" if d[d["mode"] != "sequential"]["workers"].nunique() <= 1 else "best")
    if isinstance(fig, Figure):
        fig.tight_layout()
    return fig


def plot_worker_utilization(df, algorithm=None, figure=None):
    """Plot measured worker utilization by execution mode and worker count."""
    fig = figure if figure is not None else Figure(figsize=(7, 4))
    ax = fig.subplots()
    d = _comparison_frame(df, algorithm)
    if d.empty or "utilization" not in d:
        return _empty(fig, ax)
    d = d.dropna(subset=["utilization"])
    if d.empty:
        return _empty(fig, ax)
    for mode in MODES:
        m = d[d["mode"] == mode].sort_values("workers")
        if m.empty:
            continue
        x = m["workers"] if "workers" in m else range(len(m))
        ax.plot(x, m["utilization"], marker="o", label=mode, color=COLORS[mode])
    ax.set_xlabel("Number of workers")
    from matplotlib.ticker import PercentFormatter
    ax.set_ylabel("Worker utilization")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xticks(sorted(d["workers"].dropna().unique()))
    ax.set_ylim(0, 1.05)
    ax.set_title("Worker utilization")
    ax.legend()
    if isinstance(fig, Figure):
        fig.tight_layout()
    return fig


def plot_memory_consumption(df, algorithm=None, figure=None):
    """Plot peak RAM consumption by execution mode."""
    fig = figure if figure is not None else Figure(figsize=(7, 4))
    ax = fig.subplots()
    d = _comparison_frame(df, algorithm)
    column = "peak_ram_mb" if "peak_ram_mb" in d else "memory_mb" if "memory_mb" in d else None
    if d.empty or column is None:
        return _empty(fig, ax)
    d = d.dropna(subset=[column])
    if d.empty:
        return _empty(fig, ax)
    values = [d[d["mode"] == mode][column].min() if not d[d["mode"] == mode].empty else np.nan
              for mode in MODES]
    present = [(mode, value) for mode, value in zip(MODES, values) if not np.isnan(value)]
    if not present:
        return _empty(fig, ax)
    bars = ax.barh([mode for mode, _ in present], [value for _, value in present],
                   color=[COLORS[mode] for mode, _ in present])
    ax.bar_label(bars, fmt="%.1f MB", padding=4, fontsize=9)
    ax.margins(x=0.25)
    ax.invert_yaxis()
    ax.set_xlabel("Peak memory (MB)")
    ax.set_title("Lowest recorded peak RAM per mode")
    if isinstance(fig, Figure):
        fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Integration: feed the REAL experiment results / monitoring records to the charts
# ---------------------------------------------------------------------------
import json
import os

import pandas as pd

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
_NUMERIC = ("size", "workers", "chunk_size", "time", "speedup", "efficiency",
            "utilization", "peak_ram_mb")
_REQUIRED = ("algorithm", "mode", "size", "workers", "chunk_size", "time", "scheduling",
             "speedup", "efficiency", "utilization", "peak_ram_mb")


def results_to_frame(results):
    """Experiment results -> DataFrame with the column names every chart expects.
    results = list of rows from run_experiment() (the 'raw' result is ignored), a DataFrame,
    or the path of a CSV written by save_rows(). Missing columns are created empty, numbers are
    converted, and speedup / efficiency are computed from the sequential row when missing.
    Never raises on empty input - returns an empty frame."""
    if isinstance(results, (str, os.PathLike)):
        df = pd.read_csv(results)
    elif isinstance(results, pd.DataFrame):
        df = results.copy()
    else:
        df = pd.DataFrame([{k: v for k, v in r.items() if k != "raw"} for r in (results or [])])
    if df.empty:
        return _filter_results(pd.DataFrame(columns=list(_REQUIRED)))
    for col in _REQUIRED:
        if col not in df:
            df[col] = np.nan
    for col in _NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df["speedup"].isna().all():                      # needs a sequential baseline
        base = df[df["mode"] == "sequential"].groupby(["algorithm", "size"])["time"].min()
        for i, r in df.iterrows():
            t = base.get((r["algorithm"], r["size"]))
            if t and r["time"]:
                df.at[i, "speedup"] = t / r["time"]
                df.at[i, "efficiency"] = t / r["time"] / r["workers"]
    return _filter_results(df)                          # adds dataset_size / n_workers


def _save(fig, path):
    fig.savefig(path, dpi=130)
    return path


def save_experiment_charts(results, out_dir=None, prefix="", records=None):
    """Draw the charts from real results and save them (PNG) in the results directory.

    The four required charts : execution time, speedup/efficiency, chunk size, worker timeline
    Extra Task 5 charts       : scalability, worker utilization, memory consumption
    results : rows of run_experiment() / DataFrame / CSV path (see results_to_frame)
    records : task records for the worker timeline; by default raw['monitor_records'] of the
              last parallel row of each algorithm. Empty data -> a chart saying 'No data yet'.
    Returns the list of saved files."""
    out_dir = out_dir or RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)
    df = results_to_frame(results)
    rows = results if isinstance(results, (list, tuple)) else []
    paths = []
    algorithms = list(df["algorithm"].dropna().unique()) or [None]
    for alg in algorithms:
        d = df if alg is None else df[df["algorithm"] == alg]
        par = d[d["mode"].isin(PARALLEL_MODES)]
        sizes = par["dataset_size"].dropna() if not par.empty else d["dataset_size"].dropna()
        size = int(sizes.max()) if len(sizes) else 0
        tag = f"{prefix}{alg}_{size}"

        recs, n_w, title = records, None, "Worker timeline"
        if recs is None:                                # the last parallel run of this algorithm
            for r in reversed(rows):
                if (r.get("algorithm") == alg and r.get("mode") != "sequential"
                        and r.get("raw", {}).get("monitor_records")):
                    recs, n_w = r["raw"]["monitor_records"], r.get("workers")
                    title = (f"{alg} - {r['mode']} - {r.get('scheduling')}"
                             f"{' + load balancing' if r.get('load_balancing') else ''}")
                    break
        try:
            timeline = plot_worker_timeline(recs or [], title, n_workers=n_w)
        except (ValueError, KeyError):                   # inconsistent records: never crash
            timeline = plot_worker_timeline([], title)   # draws "No data yet"

        figs = {
            "execution_time": plot_execution_time(d, algorithm=alg),
            "speedup_efficiency": plot_speedup_efficiency(d, size, algorithm=alg),
            "chunk_size": plot_chunk_size(d, size, algorithm=alg),
            "worker_timeline": timeline,
            "scalability": plot_scalability(d, algorithm=alg),
            "worker_utilization": plot_worker_utilization(d, algorithm=alg),
            "memory": plot_memory_consumption(d, algorithm=alg),
        }
        for name, fig in figs.items():
            paths.append(_save(fig, os.path.join(out_dir, f"{tag}_{name}.png")))
    return paths


def build_results_figure(chart_kind, rows):
    """Build GUI charts, keeping algorithm, size and dataset/config identities separate.

    Timeline deliberately shows one run (the last selected row, or the latest row).
    The other charts draw each workload in its own panel; no cross-algorithm baseline.
    """
    if not rows:
        return None, "No experiment results yet."
    if chart_kind == "worker_timeline":
        latest = rows[-1]
        records = latest.get("raw", {}).get("monitor_records", [])
        if not records:
            return None, "No task records for the selected/latest run. Run an experiment or select a run with records."
        name = f"{latest.get('algorithm')} | {latest.get('mode')} | {latest.get('size')} items"
        try:
            return plot_worker_timeline(records, title=name, n_workers=latest.get("workers")), None
        except ValueError as exc:
            return None, f"Inconsistent timeline records: {exc}"
    df = results_to_frame(rows)
    df = df.dropna(subset=["algorithm", "dataset_size"])
    if df.empty:
        return None, "No valid algorithm/dataset results."
    funcs = {"execution_time": plot_execution_time,
             "speedup_efficiency": plot_speedup_efficiency,
             "chunk_size": plot_chunk_size,
             "scalability": plot_scalability,
             "worker_utilization": plot_worker_utilization,
             "memory": plot_memory_consumption}
    if chart_kind not in funcs:
        return None, f"Unknown chart kind: {chart_kind}"
    keys = ["algorithm", "dataset_size"] + [k for k in ("dataset_id", "config_id") if k in df and df[k].notna().any()]
    groups = list(df.groupby(keys, dropna=False, sort=True))
    # Individual axes share no units/baselines across different workloads.
    n = len(groups)
    cols = 1 if chart_kind == "speedup_efficiency" else min(n, 2)
    nrows = (n + cols - 1) // cols
    fig = Figure(figsize=(max(8, 6 * cols), max(4, 3.7 * nrows)), layout="constrained")
    panels = np.asarray(fig.subfigures(nrows, cols, squeeze=False)).ravel()
    for panel, (key, d) in zip(panels, groups):
        algo, size = key[:2]
        size = int(size)
        kwargs = {"algorithm": algo, "figure": panel}
        if chart_kind in ("speedup_efficiency", "chunk_size"):
            kwargs["dataset_size"] = size
        funcs[chart_kind](d, **kwargs)
        info = f"{algo} | {size:,} items"
        if len(key) > 2:
            info += " | " + " / ".join(str(x) for x in key[2:] if pd.notna(x))
        # Speedup plot already uses the subfigure title: replace with consistent identity.
        panel.suptitle(info, fontsize=10)
    for panel in panels[n:]:
        panel.set_visible(False)
    return fig, None
