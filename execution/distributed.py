"""Mode 3 - Distributed processing WITHOUT Dask (Task 1).

Architecture (a small master/worker cluster):

    coordinator (main process)  <--- one Pipe per worker --->  worker 0, 1, 2 ...

  * The big read-only data (K-Means points / graph) is sent to every worker ONCE when it
    starts. After that only small messages travel: a task = (chunk range), a result,
    and "state updates" (new K-Means centers / new PageRank ranks) once per iteration.
  * Every worker holds ONE task at a time, the coordinator gives the next chunk to
    whoever becomes free  ->  dynamic scheduling.
  * The coordinator always knows which task is on which worker, so when a worker dies
    it can put exactly that task back in the queue (see fault_tolerance/recovery.py).

Workers are real processes started with the "spawn" method (the same as Windows),
so this behaves the same on Windows, Linux and macOS.
"""
import math
import os
import pickle
import threading
import time
from collections import deque, defaultdict
from multiprocessing import connection, get_context

import numpy as np

from algorithms.kmeans import kmeans_iterate
from algorithms.graph import pagerank_iterate
from datasets.generators import make_chunks
from load_balancing.balancer import chunk_costs, kmeans_chunk_costs
from fault_tolerance.recovery import (ClusterFailure, EventLog, FailurePlan,
                                      StopRequested, recovery_report)
from monitoring.performance import merge_summaries, run_one, summarize

CTX = get_context("spawn")
PROTOCOL = pickle.HIGHEST_PROTOCOL


# =====================================================================
# Worker process
# =====================================================================
def worker_main(slot, conn, shared):
    """Runs inside a worker process: wait for messages, run tasks, send results."""
    shared = dict(shared)
    try:
        conn.send_bytes(pickle.dumps(("ready", os.getpid()), PROTOCOL))
        while True:
            try:
                msg = pickle.loads(conn.recv_bytes())
            except (EOFError, OSError):          # coordinator is gone
                break
            kind = msg[0]
            if kind == "stop":
                break
            if kind == "update":                  # new centers / ranks
                shared.update(msg[1])
            elif kind == "task":
                _, round_id, task_id, chunk, task_name = msg
                rec = run_one(task_id, chunk, {**shared, "task": task_name}, slot)
                rec["pid"] = os.getpid()
                conn.send_bytes(pickle.dumps(("done", round_id, rec), PROTOCOL))
    finally:
        conn.close()


# =====================================================================
# Coordinator
# =====================================================================
class DistributedCluster:
    """A small cluster of worker processes with fault tolerance.

    shared          : dict with the read-only data every worker needs
                      (e.g. {"points": X, "centers": c0}  or  {"indptr":..., "indices":...})
    respawn         : True  -> a failed worker is replaced by a new process
                      False -> the remaining workers finish the job
    max_retries     : how many times ONE task may be re-run after failures / errors
    task_timeout    : seconds; a worker that keeps one task longer is treated as failed
    failure_plan    : FailurePlan -> kill a worker on purpose (fault-tolerance test)
    event_callback  : called with every event dict (the GUI shows the log)
    progress_callback(done, total, round) : called after every completed task
    """

    def __init__(self, n_workers, shared, respawn=True, max_retries=3,
                 task_timeout=None, failure_plan=None, max_respawns_per_worker=5,
                 event_callback=None, progress_callback=None, stop_event=None):
        if n_workers < 1:
            raise ValueError("n_workers must be >= 1")
        self.n_workers = n_workers
        self.static_shared = shared
        self.respawn = respawn
        self.max_retries = max_retries
        self.task_timeout = task_timeout
        self.failure_plan = failure_plan
        self.max_respawns = max_respawns_per_worker
        self.progress_callback = progress_callback
        self.stop_event = stop_event
        self.log = EventLog(event_callback)

        self.state = {}                 # latest broadcast (centers / ranks) for new workers
        self.slots = {}
        self.round = 0
        self.total_done = 0
        self.worker_failures = 0
        self.rescheduled = 0
        self.bytes_sent = 0
        self.bytes_received = 0
        self.serialize_time = 0.0
        self.startup_time = 0.0
        self._first_run_t = None
        self._respawn_queue = deque()
        self._threads = []
        self._stop = False
        self._started = False

    # ----------------------------------------------------------- lifecycle
    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    def start(self, timeout=120):
        t = time.time()
        for slot in range(self.n_workers):
            self._spawn(slot)
        self._started = True
        while not all(s["ready"] for s in self.slots.values() if s["alive"]):
            if time.time() - t > timeout:
                raise ClusterFailure("workers did not start in time")
            self._pump(0.05)
            self._do_respawns()
        if not any(s["alive"] for s in self.slots.values()):
            raise ClusterFailure("no worker could be started")
        self.startup_time = time.time() - t
        self.log.add("cluster_started", workers=self.n_workers,
                     startup_time=round(self.startup_time, 3))

    def stop(self):
        for t in self._threads:
            t.join(timeout=10)
        for s in self.slots.values():
            if s["alive"]:
                try:
                    s["conn"].send_bytes(pickle.dumps(("stop",), PROTOCOL))
                except (OSError, ValueError):
                    pass
        for s in self.slots.values():
            s["proc"].join(timeout=2)
            if s["proc"].is_alive():
                s["proc"].terminate()
                s["proc"].join(timeout=2)
            try:
                s["conn"].close()
            except OSError:
                pass
            s["alive"] = False
        self._started = False

    def request_stop(self):
        """Called by the GUI Stop button (from another thread)."""
        self._stop = True

    def status(self):
        """One dict per worker - for the GUI 'worker status' table."""
        return [dict(worker=slot, pid=s["pid"], alive=s["alive"], ready=s["ready"],
                     current_task=None if s["current"] is None else s["current"][0],
                     completed=s["completed"], restarts=s["restarts"])
                for slot, s in sorted(self.slots.items())]

    @property
    def active_workers(self):
        return sum(1 for s in self.slots.values() if s["alive"] and s["ready"])

    # ------------------------------------------------------ process control
    def _spawn(self, slot):
        spawned_at = time.time()          # before start(): start() itself takes time
        parent_conn, child_conn = CTX.Pipe(duplex=True)
        proc = CTX.Process(target=worker_main, args=(slot, child_conn, self.static_shared),
                           daemon=True)
        proc.start()
        child_conn.close()              # so the parent sees EOF when the worker dies
        old = self.slots.get(slot)
        self.slots[slot] = dict(proc=proc, conn=parent_conn, pid=proc.pid, alive=True,
                                ready=False, current=None, spawned_at=spawned_at,
                                completed=old["completed"] if old else 0,
                                restarts=old["restarts"] + 1 if old else 0)

    def _send(self, slot, obj):
        t = time.perf_counter()
        data = pickle.dumps(obj, PROTOCOL)
        self.serialize_time += time.perf_counter() - t
        self.slots[slot]["conn"].send_bytes(data)
        self.bytes_sent += len(data)

    def _kill(self, slot):
        s = self.slots[slot]
        try:
            s["proc"].terminate()
        except OSError:
            pass

    # ------------------------------------------------------------ messages
    def _pump(self, timeout):
        """Read the messages that are ready and check that the workers are healthy.
        Returns a list of ("done", slot, round_id, record)."""
        out = []
        conns = {s["conn"]: slot for slot, s in self.slots.items() if s["alive"]}
        if conns:
            ready = connection.wait(list(conns), timeout=timeout)
        else:
            time.sleep(timeout)
            ready = []

        for c in ready:
            slot = conns[c]
            # skip if this slot died/was respawned while we were reading (stale connection)
            if not self.slots[slot]["alive"] or self.slots[slot]["conn"] is not c:
                continue
            try:
                raw = c.recv_bytes()
            except (EOFError, OSError):
                self._on_failure(slot, "connection lost")
                continue
            self.bytes_received += len(raw)
            msg = pickle.loads(raw)
            if msg[0] == "ready":
                self._on_ready(slot, msg[1])
            elif msg[0] == "done":
                out.append(("done", slot, msg[1], msg[2]))

        # health checks: dead process (and nothing left to read) / task time-out
        now = time.time()
        for slot, s in list(self.slots.items()):
            if not s["alive"]:
                continue
            if not s["proc"].is_alive():
                try:
                    has_data = s["conn"].poll()
                except (OSError, EOFError):
                    has_data = False
                if not has_data:
                    self._on_failure(slot, "process died")
                    continue
            if (self.task_timeout and s["current"] is not None
                    and now - s["current"][1] > self.task_timeout):
                self._kill(slot)
                self._on_failure(slot, f"task time-out ({self.task_timeout}s)")
        return out

    def _on_ready(self, slot, pid):
        s = self.slots[slot]
        s["pid"], s["ready"] = pid, True
        if self.state:                  # give a (re)started worker the latest centers / ranks
            try:
                self._send(slot, ("update", self.state))
            except (OSError, ValueError):
                self._on_failure(slot, "failed while syncing state")
                return
        if s["restarts"] > 0:
            self.log.add("worker_ready_again", worker=slot, pid=pid,
                         startup_time=round(time.time() - s["spawned_at"], 3))
        else:
            self.log.add("worker_started", worker=slot, pid=pid)

    # ------------------------------------------------------ fault handling
    def _on_failure(self, slot, reason):
        s = self.slots[slot]
        if not s["alive"]:
            return
        s["alive"] = False
        self._kill(slot)
        s["proc"].join(timeout=1)
        try:
            s["conn"].close()
        except OSError:
            pass
        lost = s["current"][0] if s["current"] else None
        s["current"] = None
        self.worker_failures += 1
        self.log.add("worker_failed", worker=slot, pid=s["pid"], reason=reason,
                     lost_task=lost)

        if lost is not None and self._run is not None:
            self._requeue(lost, slot)

        if self.respawn and s["restarts"] < self.max_respawns:
            self._respawn_queue.append(slot)      # done by _do_respawns(), after re-dispatch
        else:
            self.log.add("worker_removed", worker=slot,
                         remaining=sum(1 for x in self.slots.values() if x["alive"]))

    _run = None

    def _do_respawns(self):
        """Restart failed workers. Called after the lost tasks were given to the other
        workers, because starting a process takes a few hundred ms."""
        while self._respawn_queue:
            slot = self._respawn_queue.popleft()
            s = self.slots[slot]
            if not s["alive"] and not s.get("spawning"):
                s["spawning"] = True
                self.log.add("worker_respawning", worker=slot)
                # in a background thread: the coordinator keeps working meanwhile
                t = threading.Thread(target=self._spawn, args=(slot,), daemon=True)
                self._threads.append(t)
                t.start()

    def _requeue(self, task, slot):
        run = self._run
        run["attempts"][task] += 1
        run["lost_at"].setdefault(task, time.time())
        if run["attempts"][task] > self.max_retries:
            run["unrecoverable"][task] = f"lost {run['attempts'][task]} times"
            self.log.add("task_unrecoverable", task=task)
            return
        run["pending"].appendleft(task)
        self.rescheduled += 1
        self.log.add("task_rescheduled", task=task, attempt=run["attempts"][task] + 1,
                     from_worker=slot)

    def _maybe_inject_failure(self):
        plan = self.failure_plan
        if plan is None or plan.fired:
            return
        due = ((plan.after_tasks is not None and self.total_done >= plan.after_tasks) or
               (plan.after_seconds is not None and self._first_run_t is not None and
                time.time() - self._first_run_t >= plan.after_seconds))
        s = self.slots.get(plan.worker)
        if due and s and s["alive"] and s["ready"] and s["current"] is not None:
            plan.fired = True
            self.log.add("failure_injected", worker=plan.worker, pid=s["pid"],
                         task=s["current"][0])
            self._kill(plan.worker)       # the coordinator must DETECT it by itself

    # ----------------------------------------------------------- broadcast
    def broadcast(self, update):
        """Send new shared values (K-Means centers / PageRank ranks) to every worker."""
        self.state.update(update)
        for slot, s in list(self.slots.items()):
            if s["alive"] and s["ready"]:
                try:
                    self._send(slot, ("update", update))
                except (OSError, ValueError):
                    self._on_failure(slot, "failed while sending an update")

    # ------------------------------------------------------------- one round
    def run_chunks(self, chunks, task_name, costs=None):
        """Run one task per chunk on the workers. Returns (records, summary).
        costs (optional, one number per chunk) = load balancing: the most expensive chunks
        are handed out first, so a free worker never ends up with the heavy chunk last
        (same rule as balanced_plan, but applied while the work is running).

        Survives worker failures (see fault_tolerance/recovery.py). Raises
        ClusterFailure when the work cannot be finished, StopRequested after
        request_stop()."""
        if not self._started:
            raise RuntimeError("call start() first (or use `with DistributedCluster(...)`)")
        self.round += 1
        n = len(chunks)
        t0 = time.time()
        self._first_run_t = self._first_run_t or t0
        failures0, resched0 = self.worker_failures, self.rescheduled
        sent0, recv0 = self.bytes_sent, self.bytes_received
        order = range(n) if costs is None else sorted(range(n), key=lambda i: costs[i],
                                                       reverse=True)
        run = self._run = dict(pending=deque(order), attempts=defaultdict(int),
                               done={}, lost_at={}, unrecoverable={})
        try:
            while len(run["done"]) + len(run["unrecoverable"]) < n:
                if self._stop or (self.stop_event is not None and self.stop_event.is_set()):
                    raise StopRequested("stopped by the user")
                if not any(s["alive"] or s.get("spawning") for s in self.slots.values()) \
                        and not self._respawn_queue:
                    left = sorted(set(range(n)) - set(run["done"]))
                    raise ClusterFailure(
                        f"all workers failed and respawn is off/exhausted; "
                        f"{len(left)} tasks unfinished: {left[:10]}")

                # 1) give a task to every free worker (dynamic scheduling)
                for slot, s in list(self.slots.items()):
                    if s["alive"] and s["ready"] and s["current"] is None and run["pending"]:
                        task = run["pending"].popleft()
                        s["current"] = (task, time.time())
                        try:
                            self._send(slot, ("task", self.round, task, chunks[task], task_name))
                        except (OSError, ValueError):
                            self._on_failure(slot, "failed while sending a task")

                self._do_respawns()
                self._maybe_inject_failure()

                # 2) collect results (this also detects dead workers)
                for _, slot, round_id, rec in self._pump(0.05):
                    s = self.slots[slot]
                    s["current"] = None
                    if round_id != self.round or rec["task"] in run["done"]:
                        continue                                  # stale / duplicate
                    task = rec["task"]
                    if not rec["ok"]:                             # exception inside the task
                        self.log.add("task_error", task=task, worker=slot, error=rec["result"])
                        self._requeue(task, slot)
                        if task in run["unrecoverable"]:
                            run["unrecoverable"][task] = rec["result"]
                        continue
                    rec["worker"] = slot
                    rec["round"] = self.round
                    rec["attempts"] = run["attempts"][task] + 1
                    rec["recovered"] = task in run["lost_at"]
                    run["done"][task] = rec
                    s["completed"] += 1
                    self.total_done += 1
                    if rec["recovered"]:
                        self.log.add("task_recovered", task=task, worker=slot,
                                     recovery_time=round(time.time() - run["lost_at"][task], 3))
                    if self.progress_callback:
                        self.progress_callback(len(run["done"]), n, self.round)

            if run["unrecoverable"]:
                raise ClusterFailure(f"unrecoverable tasks: {run['unrecoverable']}")

            records = [run["done"][i] for i in range(n)]
            wall = time.time() - t0
            summary = summarize(records, wall, self.n_workers)
            summary.update(worker_failures=self.worker_failures - failures0,
                           rescheduled=self.rescheduled - resched0,
                           bytes_sent=self.bytes_sent - sent0,
                           bytes_received=self.bytes_received - recv0)
            return records, summary
        finally:
            self._run = None


# =====================================================================
# Algorithms on top of the cluster
# =====================================================================
def _finish(cluster, all_records, summaries, total_time, extra):
    summary = merge_summaries(summaries, dict(
        worker_failures=cluster.worker_failures,
        rescheduled=cluster.rescheduled,
        bytes_sent=cluster.bytes_sent,
        bytes_received=cluster.bytes_received,
        serialize_time=round(cluster.serialize_time, 4),
        startup_time=round(cluster.startup_time, 3)))
    out = dict(total_time=total_time, task_records=all_records, summary=summary,
               events=cluster.log.events, recovery=recovery_report(cluster.log.events))
    out.update(extra)
    return out


def run_kmeans_distributed(X, centers, n_workers=4, chunk_size=10_000, max_iter=100,
                           tol=1e-6, load_balancing=False, **cluster_kwargs):
    """Distributed K-Means: the points go to the workers once, every iteration only the
    new centers are broadcast and the partial sums come back.
    load_balancing: hand out the chunks heaviest-first (see DistributedCluster.run_chunks).
    cluster_kwargs: respawn, max_retries, task_timeout, failure_plan,
                    event_callback, progress_callback."""
    X = np.asarray(X, dtype=float)
    centers = np.asarray(centers, dtype=float)
    chunks = make_chunks(len(X), chunk_size)
    costs = kmeans_chunk_costs(chunks) if load_balancing else None
    records, summaries = [], []

    with DistributedCluster(n_workers, dict(points=X, centers=centers),
                            **cluster_kwargs) as cluster:
        t0 = time.time()

        def run_round(c):
            cluster.broadcast({"centers": c})
            recs, summ = cluster.run_chunks(chunks, "kmeans", costs)
            records.extend(recs)
            summaries.append(summ)
            return [r["result"] for r in recs]

        final_centers, iterations, sse = kmeans_iterate(
            run_round, centers, max_iter, tol,
            stop_requested=(cluster.stop_event.is_set if cluster.stop_event is not None else None))
        total_time = time.time() - t0
        return _finish(cluster, records, summaries, total_time,
                       dict(centers=final_centers, iterations=iterations, sse=sse))


def run_graph_distributed(indptr, indices, sources, n_workers=4, chunk_size=1000,
                          damping=0.85, max_iter=100, tol=1e-6,
                          algorithms=("bfs", "pagerank", "degree"), load_balancing=False,
                          **cluster_kwargs):
    """Distributed BFS + PageRank + Degree Centrality on a CSR graph.
      BFS      : tasks = groups of source nodes (independent searches)
      PageRank : tasks = chunks of nodes; ranks are broadcast every iteration and the
                 partial rank arrays come back (an iterative job with synchronisation)
      Degree   : tasks = chunks of nodes
    load_balancing: node chunks are handed out heaviest-first (cost = edges in the chunk,
                    chunk_costs from load_balancing/balancer.py)"""
    n = len(indptr) - 1
    sources = list(sources)
    shared = dict(indptr=indptr, indices=indices, sources=sources, damping=damping,
                  ranks=np.full(n, 1.0 / n))
    node_chunks = make_chunks(n, chunk_size)
    node_costs = chunk_costs(node_chunks, indptr) if load_balancing else None
    bfs_chunks = make_chunks(len(sources), max(1, math.ceil(len(sources) / n_workers)))
    records, summaries, times, results, extra = [], [], {}, {}, {}

    with DistributedCluster(n_workers, shared, **cluster_kwargs) as cluster:
        if "bfs" in algorithms:
            t = time.time()
            recs, summ = cluster.run_chunks(bfs_chunks, "bfs")
            results["bfs"] = {src: d for r in recs for src, d in r["result"].items()}
            records.extend(recs); summaries.append(summ)
            times["bfs"] = time.time() - t

        if "pagerank" in algorithms:
            t = time.time()

            def run_round(ranks):
                cluster.broadcast({"ranks": ranks})
                recs, summ = cluster.run_chunks(node_chunks, "pagerank", node_costs)
                records.extend(recs)
                summaries.append(summ)
                return [r["result"] for r in recs]

            ranks, iterations = pagerank_iterate(
                run_round, indptr, damping, max_iter, tol,
                stop_requested=(cluster.stop_event.is_set if cluster.stop_event is not None else None))
            results["pagerank"] = ranks
            extra["pagerank_iterations"] = iterations
            times["pagerank"] = time.time() - t

        if "degree" in algorithms:
            t = time.time()
            recs, summ = cluster.run_chunks(node_chunks, "degree", node_costs)
            deg = np.zeros(n)
            for r in recs:
                for node, value in r["result"]:
                    deg[node] = value
            results["degree"] = deg
            records.extend(recs); summaries.append(summ)
            times["degree"] = time.time() - t

        return _finish(cluster, records, summaries, sum(times.values()),
                       dict(results=results, times=times, **extra))
