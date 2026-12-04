"""Throughput and latency benchmark.

* single process, one call at a time  -> per-call latency p50/p95/p99
* single process, batched             -> throughput of the batch path
* multiprocessing pool (N workers)    -> throughput; each worker loads the model once
Results are extrapolated to the configured daily volume (default 100,000 calls/day).
"""

from __future__ import annotations

import ctypes
import multiprocessing as mp
import os
import platform
import time
from typing import Any

import numpy as np

from ..config import CONFIG, Config

_WORKER_ENGINE = None


def machine_specs() -> dict[str, Any]:
    return {"platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor() or _cpu_model(), "python": platform.python_version(),
            "logical_cpus": os.cpu_count(), "ram_gb": _ram_gb()}


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def _ram_gb() -> float | None:
    try:
        if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
            return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
        if platform.system() == "Windows":
            class MemStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            stat = MemStatus()
            stat.dwLength = ctypes.sizeof(MemStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return round(stat.ullTotalPhys / 2**30, 1)
    except (OSError, ValueError, AttributeError):
        pass
    return None


def _init_worker() -> None:
    global _WORKER_ENGINE
    from ..engine import AuditEngine
    _WORKER_ENGINE = AuditEngine.from_artifacts()


def _audit_chunk(chunk: list[dict[str, Any]]) -> int:
    return len(_WORKER_ENGINE.audit_many(chunk))


def _noop(_: int) -> int:
    return 0


def _percentiles(latencies_ms: list[float]) -> dict[str, float]:
    arr = np.array(latencies_ms)
    return {f"p{q}": round(float(np.percentile(arr, q)), 3) for q in (50, 95, 99)} | \
        {"mean": round(float(arr.mean()), 3), "max": round(float(arr.max()), 3)}


def run_benchmark(engine: Any, calls: list[dict[str, Any]], cfg: Config = CONFIG) -> dict[str, Any]:
    calls = calls[: cfg.benchmark_calls]
    n = len(calls)

    latencies = []
    t0 = time.perf_counter()
    for c in calls:
        s = time.perf_counter()
        engine.audit(c)
        latencies.append((time.perf_counter() - s) * 1000)
    single_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    engine.audit_many(calls)
    batch_s = time.perf_counter() - t0

    workers = cfg.benchmark_workers or os.cpu_count() or 1
    chunks = [calls[i:i + 50] for i in range(0, n, 50)]
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
        pool.map(_noop, range(workers))          # wait until every worker has loaded the model
        startup_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        done = sum(pool.map(_audit_chunk, chunks))
        multi_s = time.perf_counter() - t1
    assert done == n

    rates = {"single_sequential": n / single_s, "single_batched": n / batch_s, "multiprocess": n / multi_s}
    per_day = cfg.daily_volume
    return {
        "machine": machine_specs(),
        "calls_benchmarked": n,
        "workers": workers,
        "latency_ms_single_call": _percentiles(latencies),
        "throughput_calls_per_s": {k: round(v, 1) for k, v in rates.items()},
        "pool_startup_s": round(startup_s, 2),
        "daily_volume": per_day,
        "time_for_daily_volume_min": {k: round(per_day / v / 60, 2) for k, v in rates.items()},
        "required_avg_rate_calls_per_s": round(per_day / 86_400, 2),
        "mean_turns_per_call": round(float(np.mean([len(c.get("turns") or []) for c in calls])), 1),
    }
