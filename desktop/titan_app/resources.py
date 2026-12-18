"""Shared CPU budget and cancellable pressure checks for Titan jobs."""

import logging
import os
import sys
from threading import local
from time import monotonic, sleep

import psutil


def _setting(name, default, maximum):
    value = int(os.environ.get(name, default))
    if not 1 <= value <= maximum:
        raise ValueError(f"{name} must be between 1 and {maximum}.")
    return value


LIMIT = min(80, _setting("TITAN_RESOURCE_PERCENT", 80, 100))
CPU_BUDGET = min(16, max(1, (os.cpu_count() or 1) * LIMIT // 100))
MAX_WORKERS = min(CPU_BUDGET, _setting("TITAN_MAX_WORKERS", 2, 8))
_state = local()


def configure_resources():
    """Use the same CPU subset across independently started Titan processes."""
    proc = psutil.Process()
    budget = CPU_BUDGET
    if hasattr(proc, "cpu_affinity"):
        try:
            allowed = sorted(proc.cpu_affinity())
            budget = min(budget, len(allowed))
            if len(allowed) > budget:
                proc.cpu_affinity(allowed[:budget])
        except (psutil.Error, OSError) as exc:
            logging.warning("Cannot set CPU affinity. Thread and load limits remain active. %s", exc)
    threads = budget
    if "numba" in sys.modules:
        # Numba rejects changes to its environment setting after pool creation.
        import numba
        if numba.get_num_threads() > threads:
            numba.set_num_threads(threads)
    else:
        os.environ["NUMBA_NUM_THREADS"] = str(min(threads, int(os.getenv("NUMBA_NUM_THREADS", threads))))
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"


def limited_workers(requested):
    """Constrain the parent before launching workers so they inherit its CPU set."""
    if requested < 1:
        raise ValueError("At least one worker is required.")
    configure_resources()
    return min(requested, MAX_WORKERS)


def wait_for_capacity(stop=None, progress=None, *, reserve=0):
    """Defer a new unit of work at high machine load. Never interrupt a camera call."""
    now = monotonic()
    if stop is not None and stop.is_set():
        raise InterruptedError("Stopped while checking resource use.")
    if not reserve and now < getattr(_state, "next_sample", 0.):
        return
    while True:
        memory = psutil.virtual_memory()
        # The first non-blocking psutil sample in a thread is meaningless.
        if now >= getattr(_state, "next_sample", 0.):
            _state.cpu = psutil.cpu_percent(interval=None if hasattr(_state, "cpu") else .1)
            _state.next_sample = now + .5
        cpu = _state.cpu
        if cpu < LIMIT and memory.percent + 100 * reserve / memory.total < LIMIT:
            return
        if progress:
            progress(0, 0, f"Waiting for resources / CPU {cpu:.0f}% / RAM {memory.percent:.0f}% / limit {LIMIT}%")
        if stop is None:
            sleep(.5)
        elif stop.wait(.5):
            raise InterruptedError("Stopped while waiting for resources.")
        now = monotonic()
