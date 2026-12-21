"""Dask Distributed execution backend.

This module is intentionally independent from ``execution.distributed``.  It uses a
LocalCluster and Client, while reusing the project's existing one-chunk algorithm
functions through ``monitoring.performance.run_one``.
"""
from __future__ import annotations

import time
import os
from collections import defaultdict
from typing import Callable

import numpy as np
from dask.distributed import Client, LocalCluster, as_completed, get_worker

from algorithms.kmeans import kmeans_iterate
from algorithms.graph import combine_pagerank, pagerank_iterate
from datasets.generators import make_chunks
from load_balancing.balancer import chunk_costs, kmeans_chunk_costs
from monitoring.performance import merge_summaries, run_one, summarize


def _terminate_worker():
    """Called inside a worker for the fault-tolerance demonstration."""
    os._exit(1)


def _dask_run_one(task_id, chunk, task_name, shared):
    """Run one existing project task inside a Dask worker."""
    worker = get_worker()
    record = run_one(task_id, chunk, {**shared, "task": task_name}, worker.address)
    record["worker_address"] = worker.address
    record["worker_pid"] = getattr(worker, "pid", None)
    return record


class DaskEngine:
    """Own a LocalCluster/Client pair and execute chunked project workloads.

    ``processes`` defaults to False to make the engine safe to embed in PySide and
    test runners.  It remains configurable for process-isolated worker experiments.
    """

    def __init__(self, n_workers=4, threads_per_worker=1, processes=False,
                 memory_limit="auto", max_retries=2, task_timeout=None,
                 scheduler_port=0, event_callback=None, progress_callback=None,
                 dask_config=None, failure_plan=None, **_ignored):
        if int(n_workers) < 1:
            raise ValueError("n_workers must be >= 1")
        if int(threads_per_worker) < 1:
            raise ValueError("threads_per_worker must be >= 1")
        self.n_workers = int(n_workers)
        self.threads_per_worker = int(threads_per_worker)
        # A worker failure must not terminate the host process when embedded in a
        # test runner or GUI.  Process isolation is therefore automatic for this
        # explicit demonstration path.
        self.processes = bool(processes or failure_plan is not None)
        self.memory_limit = memory_limit
        self.max_retries = max(0, int(max_retries))
        self.task_timeout = task_timeout
        self.scheduler_port = int(scheduler_port)
        self.event_callback = event_callback
        self.progress_callback = progress_callback
        self.cluster = None
        self.client = None
        self.worker_addresses = []
        self.worker_ids = {}
        self.records = []
        self.retried_tasks = 0
        self.failed_tasks = 0
        self._started_at = None
        self._config = dask_config or {}
        self.failure_plan = failure_plan
        self.stop_event = _ignored.get("stop_event")
        self._failure_fired = False
        self.events = []
        self.round = 0

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _emit(self, kind, **data):
        event = {"type": kind, **data}
        self.events.append(event)
        if self.event_callback:
            self.event_callback(event)

    def start(self):
        self._started_at = time.time()
        self.cluster = LocalCluster(
            n_workers=self.n_workers,
            threads_per_worker=self.threads_per_worker,
            processes=self.processes,
            memory_limit=self.memory_limit,
            dashboard_address=None,
            scheduler_port=self.scheduler_port if hasattr(self, "scheduler_port") else 0,
            silence_logs="ERROR",
        )
        self.client = Client(self.cluster)
        info = self.client.scheduler_info()
        self.worker_addresses = sorted(info["workers"])
        self.worker_ids = {address: i for i, address in enumerate(self.worker_addresses)}
        self._emit("cluster_started", workers=len(self.worker_addresses), backend="dask")
        for address, worker_id in self.worker_ids.items():
            self._emit("worker_started", worker=worker_id, address=address)

    def close(self):
        if self.client is not None:
            try:
                self.client.close(timeout=5)
            except Exception:
                pass
            self.client = None
        if self.cluster is not None:
            try:
                self.cluster.close(timeout=5)
            except Exception:
                pass
            self.cluster = None

    def snapshot(self):
        """Return live Dask scheduler information for GUI/monitor integrations."""
        if self.client is None:
            return {"backend": "dask", "workers": 0}
        info = self.client.scheduler_info()
        workers = info.get("workers", {})
        return {
            "backend": "dask",
            "workers": len(workers),
            "active_workers": len(workers),
            "inactive_workers": max(0, self.n_workers - len(workers)),
            "worker_status": [
                {"worker": self.worker_ids.get(a, a), "address": a,
                 "tasks": w.get("nthreads", 0), "state": "active"}
                for a, w in workers.items()
            ],
        }

    def _submit_round(self, chunks, task_name, shared, scheduling="dynamic", costs=None):
        if self.stop_event is not None and self.stop_event.is_set():
            raise RuntimeError("Dask execution stopped by the user")
        if not chunks:
            return [], {"wall": 0.0, "n_tasks": 0, "n_failed": 0, "utilization": 0.0,
                         "imbalance": 1.0, "busy": [0.0] * self.n_workers}
        self.round += 1                      # one unique round id per submitted round
        t0 = time.time()
        futures = []
        order = list(range(len(chunks)))
        if costs is not None:
            order.sort(key=lambda i: costs[i], reverse=True)
        if scheduling == "static":
            # Fixed groups are assigned before any task starts.
            groups = [[] for _ in self.worker_addresses]
            for pos, task_id in enumerate(order):
                groups[pos % len(groups)].append(task_id)
            for group, address in zip(groups, self.worker_addresses):
                for task_id in group:
                    futures.append(self.client.submit(
                        _dask_run_one, task_id, chunks[task_id], task_name, shared,
                        workers=[address], allow_other_workers=False,
                        retries=self.max_retries, pure=False))
        else:
            for task_id in order:
                futures.append(self.client.submit(
                    _dask_run_one, task_id, chunks[task_id], task_name, shared,
                    retries=self.max_retries, pure=False))

        records = []
        done = 0
        try:
            for future, record in as_completed(futures, with_results=True):
                if self.stop_event is not None and self.stop_event.is_set():
                    for pending in futures:
                        pending.cancel()
                    raise RuntimeError("Dask execution stopped by the user")
                done += 1
                if self.progress_callback:
                    self.progress_callback(done, len(futures), getattr(self, "round", 1))
                if self.failure_plan and not self._failure_fired:
                    due = (self.failure_plan.after_tasks is not None and
                           done >= self.failure_plan.after_tasks)
                    if due and self.worker_addresses:
                        target = self.worker_addresses[self.failure_plan.worker % len(self.worker_addresses)]
                        self._failure_fired = True
                        self.retried_tasks += 1
                        self._emit("failure_injected", worker=self.failure_plan.worker,
                                   address=target)
                        try:
                            self.client.run(_terminate_worker, workers=[target])
                        except Exception as exc:
                            self._emit("worker_failure_detected", worker=self.failure_plan.worker,
                                       error=repr(exc))
                try:
                    record["worker"] = self.worker_ids.get(record.get("worker_address"), 0)
                    record["round"] = self.round
                    record["attempts"] = 1
                    records.append(record)
                except Exception:
                    self.failed_tasks += 1
                    self._emit("task_error", task=future.key, error=repr(record))
        except Exception as exc:
            self.failed_tasks += 1
            self._emit("task_error", error=repr(exc))
            raise
        records.sort(key=lambda r: r["task"])
        for record in records:
            self.records.append(record)
            self._emit("task_completed", task=record["task"], worker=record["worker"])
        summary = summarize(records, time.time() - t0, self.n_workers)
        return records, summary

    def run_kmeans(self, X, centers, chunk_size=10000, max_iter=100, tol=1e-6,
                   scheduling="dynamic", load_balancing=False):
        X = np.asarray(X, dtype=float)
        centers = np.asarray(centers, dtype=float)
        chunks = make_chunks(len(X), chunk_size)
        costs = kmeans_chunk_costs(chunks) if load_balancing else None
        points = self.client.scatter(X, broadcast=True, hash=False)
        summaries = []
        self.round = 0

        def run_round(current):
            records, summary = self._submit_round(
                chunks, "kmeans", {"points": points, "centers": current}, scheduling, costs)
            summaries.append(summary)
            return [r["result"] for r in records]

        t0 = time.time()
        final, iterations, sse = kmeans_iterate(run_round, centers, max_iter, tol)
        return _finish(self, summaries, time.time() - t0,
                       dict(centers=final, iterations=iterations, sse=sse))

    def run_graph(self, indptr, indices, sources, chunk_size=1000, damping=0.85,
                  max_iter=100, tol=1e-6, scheduling="dynamic", load_balancing=False):
        indptr = np.asarray(indptr)
        indices = np.asarray(indices)
        n = len(indptr) - 1
        node_chunks = make_chunks(n, chunk_size)
        bfs_chunks = make_chunks(len(sources), max(1, int(np.ceil(len(sources) / self.n_workers))))
        costs = chunk_costs(node_chunks, indptr) if load_balancing else None
        indptr_f = self.client.scatter(indptr, broadcast=True, hash=False)
        indices_f = self.client.scatter(indices, broadcast=True, hash=False)
        sources_f = self.client.scatter(list(sources), broadcast=True, hash=False)
        summaries, records, results, times = [], [], {}, {}
        self.round = 0

        t = time.time()
        recs, summary = self._submit_round(
            bfs_chunks, "bfs", {"indptr": indptr_f, "indices": indices_f, "sources": sources_f}, scheduling)
        records.extend(recs); summaries.append(summary)
        results["bfs"] = {src: d for r in recs for src, d in r["result"].items()}
        times["bfs"] = time.time() - t

        def run_round(ranks):
            recs, summary = self._submit_round(
                node_chunks, "pagerank",
                {"indptr": indptr_f, "indices": indices_f, "ranks": ranks, "damping": damping},
                scheduling, costs)
            records.extend(recs); summaries.append(summary)
            return [r["result"] for r in recs]

        t = time.time()
        ranks, iterations = pagerank_iterate(run_round, indptr, damping, max_iter, tol)
        results["pagerank"] = ranks
        times["pagerank"] = time.time() - t

        t = time.time()
        recs, summary = self._submit_round(
            node_chunks, "degree", {"indptr": indptr_f}, scheduling, costs)
        records.extend(recs); summaries.append(summary)
        degree = np.zeros(n)
        for rec in recs:
            for node, value in rec["result"]:
                degree[node] = value
        results["degree"] = degree
        times["degree"] = time.time() - t
        return _finish(self, summaries, sum(times.values()),
                       dict(results=results, times=times, pagerank_iterations=iterations))


def _finish(engine, summaries, total_time, extra):
    failures = 1 if engine._failure_fired else 0
    transfer = 0.0
    bytes_sent = 0
    bytes_received = 0
    if engine.client is not None:
        for worker in engine.client.scheduler_info().get("workers", {}).values():
            metrics = worker.get("metrics", {})
            transfer_value = metrics.get("transfer", 0.0) or 0.0
            if isinstance(transfer_value, dict):
                transfer_value = transfer_value.get("time", transfer_value.get("total", 0.0))
            transfer += float(transfer_value or 0.0)
            bytes_sent += int(metrics.get("bytes_sent", 0) or 0)
            bytes_received += int(metrics.get("bytes_recv", 0) or 0)
    summary = merge_summaries(summaries, dict(
        backend="dask", worker_failures=failures, rescheduled=engine.retried_tasks,
        retried_tasks=engine.retried_tasks, failed_tasks=engine.failed_tasks,
        active_workers=len(engine.worker_addresses),
        inactive_workers=max(0, engine.n_workers - len(engine.worker_addresses)),
        task_distribution=defaultdict(int), communication_overhead=transfer,
        bytes_sent=bytes_sent, bytes_received=bytes_received))
    distribution = defaultdict(int)
    for record in engine.records:
        distribution[record.get("worker", 0)] += 1
    summary["task_distribution"] = dict(distribution)
    recovery_text = ("A Dask worker was terminated; scheduler retry/recomputation was enabled."
                     if failures else "Dask retries enabled; no worker failure recorded.")
    return dict(total_time=total_time, task_records=engine.records,
                summary=summary, events=engine.events, recovery={"worker_failures": failures,
                "rescheduled": engine.retried_tasks, "text": recovery_text},
                **extra)


def run_kmeans_dask(X, centers, n_workers=4, chunk_size=10000, max_iter=100, tol=1e-6,
                    scheduling="dynamic", load_balancing=False, **kwargs):
    with DaskEngine(n_workers=n_workers, scheduling=scheduling, **kwargs) as engine:
        return engine.run_kmeans(X, centers, chunk_size, max_iter, tol, scheduling, load_balancing)


def run_graph_dask(indptr, indices, sources, n_workers=4, chunk_size=1000,
                   max_iter=100, tol=1e-6, scheduling="dynamic", load_balancing=False,
                   **kwargs):
    with DaskEngine(n_workers=n_workers, **kwargs) as engine:
        return engine.run_graph(indptr, indices, sources, chunk_size=chunk_size,
                                max_iter=max_iter, tol=tol, scheduling=scheduling,
                                load_balancing=load_balancing)
