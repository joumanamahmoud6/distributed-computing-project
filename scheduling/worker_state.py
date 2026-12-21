"""Data that lives inside each worker process
(set once when the pool starts)."""

SHARED = {}


def init_worker(shared):
    global SHARED
    SHARED = shared


def full_shared(per_round=None):
    """Big data (sent once) + small data of this round."""
    return {**SHARED, **(per_round or {})}