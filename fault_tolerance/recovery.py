"""Fault tolerance helpers (Task 1).

FailurePlan     - says WHEN and WHICH worker to kill (to test fault tolerance)
EventLog        - a time-stamped list of everything that happens (the GUI shows it)
recovery_report - turns the events into numbers + a short text for the report

--------------------------------------------------------------------------
What happens when a worker fails?   (use this in the project report)
--------------------------------------------------------------------------
Every task is "one chunk" and it is STATELESS: the result only depends on the chunk
range and on the shared data (points / graph / current centers or ranks), and the
coordinator can always send that data again. So:

  * A completed task            -> its result is already in the coordinator. SAFE.
  * The task running on the     -> lost, but the coordinator knows exactly which one
    dead worker (in flight)        (one task per worker at a time). It is put back at the
                                   front of the queue and given to another worker.
  * Tasks waiting in the queue  -> never left the coordinator. SAFE.
  * The dead worker's slot      -> a new worker process is started (respawn=True) and
                                   receives the current shared state (centers / ranks).
                                   With respawn=False the remaining workers finish alone.
  * The coordinator itself      -> NOT recoverable (it is a single point of failure;
                                   there is no checkpoint). Everything is lost.
  * Repeated failure of the     -> after `max_retries` attempts the run stops with
    same task                      ClusterFailure and names the unrecoverable tasks.

Detection: (1) the pipe to the worker closes (EOFError) - almost instant,
           (2) the process is no longer alive, (3) optional per-task time-out (hang).
"""
import time
from dataclasses import dataclass
from typing import Optional


class ClusterFailure(RuntimeError):
    """The computation cannot be completed with the configured recovery strategy."""


class StopRequested(RuntimeError):
    """The user pressed Stop in the GUI."""


@dataclass
class FailurePlan:
    """Kill one worker while it is running a task.

    worker       : which worker slot to kill (0, 1, ...)
    after_tasks  : kill after this many tasks were completed in total (None = ignore)
    after_seconds: kill this many seconds after the first run started (None = ignore)
    The worker is killed at the first moment it holds a task, so work is really lost.
    Only ONE failure is injected per plan (fired=True afterwards).
    """
    worker: int = 0
    after_tasks: Optional[int] = 5
    after_seconds: Optional[float] = None
    fired: bool = False


class EventLog:
    """List of dicts {t, type, ...}. `callback(event)` is called for each new event."""

    def __init__(self, callback=None):
        self.t0 = time.time()
        self.events = []
        self.callback = callback

    def add(self, type_, **info):
        event = dict(t=round(time.time() - self.t0, 4), type=type_, **info)
        self.events.append(event)
        if self.callback:
            try:
                self.callback(event)
            except Exception:           # a broken GUI callback must never stop the run
                pass
        return event

    def of_type(self, type_):
        return [e for e in self.events if e["type"] == type_]


def recovery_report(events):
    """Numbers + text about failures and recovery, from an event list."""
    ev = lambda t: [e for e in events if e["type"] == t]
    injected, failed = ev("failure_injected"), ev("worker_failed")
    resched, recovered = ev("task_rescheduled"), ev("task_recovered")
    respawned = ev("worker_ready_again")

    detect = None
    if injected and failed:
        detect = round(failed[0]["t"] - injected[0]["t"], 3)
    rec_times = [e["recovery_time"] for e in recovered]

    data = dict(worker_failures=len(failed),
                tasks_rescheduled=len(resched),
                tasks_recovered=len(recovered),
                workers_respawned=len(respawned),
                detection_latency=detect,
                max_recovery_time=round(max(rec_times), 3) if rec_times else None)

    lines = []                                   # (time, text) -> sorted by time below
    for e in injected:
        lines.append((e["t"], f"worker {e['worker']} killed on purpose (task {e['task']} was running)"))
    for e in failed:
        lines.append((e["t"], f"worker {e['worker']} FAILED ({e['reason']}); lost task: {e.get('lost_task')}"))
    for e in resched:
        lines.append((e["t"], f"task {e['task']} rescheduled (attempt {e['attempt']})"))
    for e in respawned:
        lines.append((e["t"], f"worker {e['worker']} restarted and ready (restart took {e['startup_time']:.2f}s)"))
    for e in recovered:
        lines.append((e["t"], f"task {e['task']} RECOVERED by worker {e['worker']} "
                              f"({e['recovery_time']:.2f}s after the failure)"))
    lines.sort(key=lambda x: x[0])
    data["text"] = "\n".join(f"[{t:.2f}s] {txt}" for t, txt in lines) if lines else "no failures"
    return data
