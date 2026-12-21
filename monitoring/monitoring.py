"""Task 5 - Monitoring Engine.

Collects while an experiment runs:
  * execution time (total and per task)
  * CPU and RAM usage (RAM = main process + all worker processes)
  * number of active workers
  * completed and failed tasks
  * events (for example "worker 2 killed" in the fault-tolerance demo)

Typical use (Task 6 / Task 7 call it like this):
    result, stats = run_monitored(run_kmeans, X, centers, label="multicore",
                                  mode="multicore", n_workers=4)
"""
import os
import sys
import time
import platform
import threading
import importlib
import psutil


# ---------------------------------------------------------------
# Task records: two formats exist in the project, we accept both
#   K-Means core : (task_id, worker_pid, start, end)
#   Task 4 file  : {"task", "worker", "start", "end", "ok", ...}
# ---------------------------------------------------------------
def normalize_record(record):
    if isinstance(record, dict):
        out = dict(task=record["task"], worker=record["worker"],
                   start=record["start"], end=record["end"],
                   ok=record.get("ok", True))
        for key in ("round", "name", "chunk", "cost", "recovered", "attempts"):
            if key in record:                          # optional extras are kept
                out[key] = record[key]
    else:
        task, worker, start, end = record
        out = dict(task=task, worker=worker, start=start, end=end, ok=True)
    out["duration"] = out["end"] - out["start"]
    return out


def worker_utilization(records, n_workers, total_time=None):

    recs = [normalize_record(r) for r in records]

    if not recs:
        return None

    # Group task intervals by worker
    intervals = {}

    for r in recs:
        intervals.setdefault(r["worker"], []).append(
            (r["start"], r["end"])
        )

    if n_workers < len(intervals) or n_workers <= 0:
        raise ValueError("Invalid number of workers")

    busy = 0.0

    # Merge overlapping intervals for each worker
    for tasks in intervals.values():

        tasks.sort()

        start, end = tasks[0]

        for s, e in tasks[1:]:

            if s <= end:
                end = max(end, e)

            else:
                busy += end - start
                start, end = s, e

        busy += end - start

    span = (
        max(r["end"] for r in recs) -
        min(r["start"] for r in recs)
    )

    if total_time is None:
        total_time = span

    if total_time < span:
        raise ValueError("Total time is shorter than task span")

    if total_time <= 0:
        return 0.0

    return busy / (total_time * n_workers)

class Monitor:
    def __init__(self, interval=0.2):
        self.interval = interval          # seconds between CPU/RAM samples
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = None
        self._reset()

    def _reset(self):
        self.label = ""
        self.total_tasks = None           # if known, progress = completed / total
        self.records = []                 # one normalized dict per finished task
        self.completed = 0
        self.failed = 0
        self.events = []                  # (elapsed seconds, text)
        self.samples = []                 # (elapsed, cpu %, ram MB, workers)
        self.peak_ram_mb = 0.0
        self._workers = None              # set by set_workers (e.g. Dask)
        self.start_time = None
        self.end_time = None
        self.expected_workers = None      # configured number of workers (known worker ids 0..n-1)
        self.submitted = 0                # tasks handed to the workers so far
        self.unrecoverable = 0            # tasks that could not be completed at all
        self.rescheduled = 0              # tasks put back in the queue after a failure
        self.worker_state = {}            # worker id -> dict(state, pid, failures)
        self._progress = None             # (round, done, total) of the distributed round running

    # ----- control -----
    def start(self, label="", total_tasks=None, n_workers=None):
        self._reset()
        self.label = label
        self.total_tasks = total_tasks
        self.expected_workers = n_workers
        for w in range(n_workers or 0):
            self.worker_state[w] = dict(state="idle", pid=None, failures=0)
        self.start_time = time.time()
        psutil.cpu_percent(interval=None)         # first call is always 0.0
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
        self._sample()                            # one last sample
        self.end_time = time.time()

    # ----- called by the algorithms / Dask code -----
    def task_done(self, record=None, failed=False):
        """Call when a task finishes. record = one task record (optional)."""
        rec = normalize_record(record) if record is not None else None
        if rec is not None and not rec["ok"]:
            failed = True
        with self._lock:
            if rec is not None:
                self.records.append(rec)
                st = self.worker_state.setdefault(rec["worker"],
                                                  dict(state="idle", pid=None, failures=0))
                if st["state"] in ("idle", "restarting"):
                    st["state"] = "active"            # it really executed a task
            if failed:
                self.failed += 1
            else:
                self.completed += 1
            self.submitted = max(self.submitted, self.completed + self.failed)

    def add_records(self, records):
        for r in records:
            self.task_done(r)

    # ----- pending tasks / worker events (distributed mode, schedulers) -----
    def task_submitted(self, n=1):
        """n tasks were handed to the workers (they are 'pending' until they finish)."""
        with self._lock:
            self.submitted += n

    @property
    def pending(self):
        with self._lock:
            return self._pending()

    def _pending(self):
        if self._progress is not None:                # distributed round in flight
            return max(0, self._progress[2] - self._progress[1])
        return max(0, self.submitted - self.completed - self.failed)

    def on_progress(self, done, total, round_id=None):
        """progress_callback of DistributedCluster: done / total tasks of the current round."""
        with self._lock:
            self._progress = None if done >= total else (round_id, done, total)

    def on_event(self, event):
        """event_callback of DistributedCluster: connects worker events to the monitor."""
        kind, slot = event.get("type"), event.get("worker")
        with self._lock:
            st = self.worker_state.setdefault(slot, dict(state="idle", pid=None, failures=0)) \
                if slot is not None else None
            if kind == "cluster_started":
                self._workers = event.get("workers")
            elif kind == "worker_started":
                st.update(state="idle", pid=event.get("pid"))
            elif kind == "worker_failed":
                st.update(state="failed", failures=st["failures"] + 1)
                self._workers = max(0, (self._workers or 0) - 1)
                if event.get("lost_task") is not None:    # the task it was running is lost
                    self.failed += 1
            elif kind == "worker_respawning":
                st["state"] = "restarting"
            elif kind == "worker_ready_again":
                st.update(state="idle", pid=event.get("pid"))
                self._workers = (self._workers or 0) + 1
            elif kind == "worker_removed":
                st["state"] = "removed"
            elif kind == "task_error":
                self.failed += 1
            elif kind == "task_rescheduled":
                self.rescheduled += 1
            elif kind == "task_unrecoverable":
                self.unrecoverable += 1
        detail = ", ".join(f"{k}={v}" for k, v in event.items() if k not in ("t", "type"))
        self.log_event(f"{kind} {detail}".strip())

    def set_workers(self, n):
        """Dask: set the number of active workers (e.g. after a worker dies)."""
        self._workers = n

    def log_event(self, text):
        with self._lock:
            self.events.append((round(self.elapsed, 3), text))

    # ----- sampling thread -----
    def _loop(self):
        while True:
            self._sample()
            if self._stop_event.wait(self.interval):
                break

    def _sample(self):
        cpu = psutil.cpu_percent(interval=None)
        ram, workers = self._ram_and_workers()
        with self._lock:
            self.peak_ram_mb = max(self.peak_ram_mb, ram)
            self.samples.append((round(self.elapsed, 3), cpu, ram, workers))

    def _ram_and_workers(self):
        main = psutil.Process(os.getpid())
        try:
            children = main.children(recursive=True)
        except psutil.Error:
            children = []
        ram = 0
        for p in [main] + children:
            try:
                ram += p.memory_info().rss
            except psutil.Error:                  # process ended meanwhile
                pass
        workers = self._workers
        if workers is None:                       # multiprocessing: one child = one worker
            try:
                workers = len(main.children())
            except psutil.Error:
                workers = 0
        return ram / 1024 ** 2, workers

    # ----- read the numbers -----
    @property
    def elapsed(self):
        if self.start_time is None:
            return 0.0
        return (self.end_time or time.time()) - self.start_time

    def snapshot(self):
        """Current numbers for the Live Monitor screen (safe to call from the GUI thread)."""
        with self._lock:
            cpu, ram, workers = (self.samples[-1][1:] if self.samples else (0.0, 0.0, 0))
            progress = None
            if self.total_tasks:
                progress = min(1.0, (self.completed + self.failed) / self.total_tasks)
            return dict(label=self.label, elapsed=self.elapsed, cpu=cpu, ram_mb=ram,
                        active_workers=workers, completed=self.completed,
                        failed=self.failed, pending=self._pending(), progress=progress,
                        last_event=self.events[-1][1] if self.events else "")

    def worker_report(self, total_time=None):
        """One dict per worker, from the REAL task records:
        worker, state, pid, tasks, failed, busy (s), load (cost of its tasks), utilization,
        first_start, last_end.  utilization = busy / total_time (total_time defaults to the
        time since start())."""
        total = total_time if total_time else self.elapsed
        with self._lock:
            ids = set(self.worker_state) | {r["worker"] for r in self.records}
            rows = []
            for w in sorted(ids):
                mine = [r for r in self.records if r["worker"] == w]
                busy = sum(r["end"] - r["start"] for r in mine)
                st = self.worker_state.get(w, {})
                state = st.get("state", "active" if mine else "idle")
                rows.append(dict(
                    worker=w, state=state, pid=st.get("pid"),
                    tasks=sum(1 for r in mine if r["ok"]),
                    failed=sum(1 for r in mine if not r["ok"]) + st.get("failures", 0),
                    busy=busy, load=sum(r.get("cost", 0) for r in mine),
                    utilization=min(1.0, busy / total) if total > 0 else 0.0,
                    first_start=min((r["start"] for r in mine), default=None),
                    last_end=max((r["end"] for r in mine), default=None)))
            return rows

    def summary(self, total_time=None):
        """Final numbers of one run (this is what the results store saves).
        total_time: length of the computation (defaults to the monitored time)."""
        report = self.worker_report(total_time)
        with self._lock:
            times = [r["end"] - r["start"] for r in self.records]
            cpus = [s[1] for s in self.samples]
            workers = [s[3] for s in self.samples]
            workers.append(len({r["worker"] for r in self.records}))   # short runs: count from records
            n_expected = self.expected_workers or len(report)
            busy = [w["busy"] for w in report]
            mean_busy = sum(busy) / len(busy) if busy else 0.0
            active = [w for w in report if w["state"] == "active"]
            return dict(time=self.elapsed,
                        peak_ram_mb=self.peak_ram_mb,
                        avg_cpu=sum(cpus) / len(cpus) if cpus else 0.0,
                        max_workers=max(workers) if workers else 0,
                        completed_tasks=self.completed,
                        failed_tasks=self.failed,
                        pending_tasks=self._pending(),
                        rescheduled_tasks=self.rescheduled,
                        unrecoverable_tasks=self.unrecoverable,
                        avg_task_time=sum(times) / len(times) if times else 0.0,
                        max_task_time=max(times) if times else 0.0,
                        worker_ids=[w["worker"] for w in report],
                        workers_active=len(active),
                        workers_inactive=max(0, n_expected - len(active)),
                        worker_status=report,
                        worker_busy=busy,
                        worker_utilization=[w["utilization"] for w in report],
                        utilization=(sum(w["utilization"] for w in report) / n_expected
                                     if report and n_expected else None),
                        imbalance=(max(busy) / mean_busy) if mean_busy > 0 else None,
                        events=list(self.events))


# ---------------------------------------------------------------
# Run any algorithm under the monitor
# ---------------------------------------------------------------
def _find_records(result):
    if isinstance(result, dict) and "task_records" in result:     # K-Means core
        return result["task_records"]
    if isinstance(result, tuple) and isinstance(result[0], list):  # Task 4: (records, summary)
        return result[0]
    return []


def run_monitored(func, *args, label="", total_tasks=None, monitor=None, pass_monitor=False , **kwargs):
    """Call func(*args, **kwargs) while monitoring it. Returns (result, stats).
    Task records returned by func are added to the monitor if it did not
    receive them live."""
    monitor = monitor or Monitor()
    monitor.start(label, total_tasks)
    if pass_monitor:
        kwargs["monitor"] = monitor
    try:
        result = func(*args, **kwargs)
    finally:
        monitor.stop()
    if monitor.completed == 0 and monitor.failed == 0:
        monitor.add_records(_find_records(result))
    return result, monitor.summary()


# ---------------------------------------------------------------
# Machine description for the report (section 4 of the report outline)
# ---------------------------------------------------------------
def machine_info():
    cpu = platform.processor() or platform.machine()
    try:                                           # Linux gives a better CPU name here
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    info = dict(cpu=cpu,
                logical_cores=os.cpu_count(),
                physical_cores=psutil.cpu_count(logical=False),
                ram_gb=round(psutil.virtual_memory().total / 1024 ** 3, 1),
                os=platform.platform(),
                python=sys.version.split()[0])
    for lib in ("numpy", "pandas", "matplotlib", "psutil", "dask", "distributed"):
        try:
            info[lib] = importlib.import_module(lib).__version__
        except ImportError:
            pass
    return info
