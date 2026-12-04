"""One spawn-based process pool shared by the streaming replay, the ASR-noise sweep and the
benchmark. Each worker loads the model once; starting a pool (importing scikit-learn and
loading the model in every worker) costs several seconds, so the pipeline pays it once."""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from typing import Any

from ..config import Config

ENGINE: Any = None
STREAM: Any = None


def init_worker() -> None:
    global ENGINE, STREAM
    from ..engine import AuditEngine
    from ..streaming import StreamingAuditor
    ENGINE = AuditEngine.from_artifacts()
    STREAM = StreamingAuditor(ENGINE)


def _ready(_: int) -> int:
    return os.getpid()


def worker_count(cfg: Config) -> int:
    return cfg.benchmark_workers or os.cpu_count() or 1


def start_pool(workers: int) -> tuple[ProcessPoolExecutor, float]:
    """(pool, seconds until every worker had loaded the model)."""
    t0 = time.perf_counter()
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=init_worker)
    list(pool.map(_ready, range(workers * 2)))
    return pool, time.perf_counter() - t0
