"""Algorithms. TASKS maps a task name to the function that processes ONE chunk."""
import os
import time

from algorithms.kmeans import kmeans_task
from algorithms.graph import pagerank_task, bfs_task, degree_task


def hang_once_task(chunk, shared):
    """DIAGNOSTIC task for the fault-tolerance tests (not an algorithm).
    The first worker that gets chunk number shared["hang_task"] hangs for a long time
    (simulates a frozen worker); the retry on another worker returns normally."""
    s, e = chunk
    if s == shared["hang_task"] and not os.path.exists(shared["flag_file"]):
        open(shared["flag_file"], "w").close()
        time.sleep(60)
    return s


TASKS = {"pagerank": pagerank_task, "bfs": bfs_task,
         "degree": degree_task, "kmeans": kmeans_task,
         "hang_once": hang_once_task}
