"""Streaming evaluation: replay every evaluation call turn by turn, check the final streaming
verdict equals the batch verdict, and measure time to detection.

Time to detection, for each gold violation the stream alerted on:
* lag (turns)      = turn at which the alert fired - turn of the violation.
                     For a missing disclosure the violation's turn is the bot turn that closes the
                     disclosure window (or the labelled turn, if earlier): the moment it exists.
* call remaining   = share of the call's turns still to come when the alert fired, i.e. how much
                     of a bad call a voice platform acting on stop_call could have cut short.

Replays run in a spawn-based process pool (each worker loads the model once), because streaming
scores every turn separately and is several times more work than a batch audit. The ASR-noise
sweep cells run in the same pool, so the workers start only once.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..config import CONFIG, Config
from ..engine import AuditEngine
from ..labels import VIOLATION_TYPES, gold_violations
from ..rules.base import canonical_speaker

from . import pool as shared


def _noise_cell(blind_path: str, n_calls: int, wer: float, seed: int, enabled: bool) -> dict[str, Any]:
    from ..labels import load_calls
    from .robustness import noise_level
    return noise_level(shared.ENGINE, load_calls(blind_path)[:n_calls], wer, seed, enabled)


def _replay_chunk(chunk: list[tuple[int, Any]]) -> list[dict[str, Any]]:
    out = []
    for index, call in chunk:
        alerts, result = shared.STREAM.replay(call, index)
        out.append({"verdict": result.to_verdict(), "alerts": [a.to_dict() for a in alerts]})
    return out


def replay_all(calls: list[Any], workers: int, noise_jobs: list[tuple] | None = None, pool: Any = None
               ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Replay every call; also run the noise-sweep cells `noise_jobs` (args for _noise_cell).
    Uses `pool` (a shared pool from report/pool.py) or, with workers <= 1, this process."""
    noise_jobs = noise_jobs or []
    indexed = list(enumerate(calls))
    if pool is None and workers <= 1:
        shared.init_worker()
        return _replay_chunk(indexed), [_noise_cell(*job) for job in noise_jobs]
    own = pool is None
    if own:
        pool, _ = shared.start_pool(workers)
    # long calls first, round-robin, so chunks take similar time
    order = sorted(indexed, key=lambda ic: -len(_turns(ic[1])))
    n_chunks = workers * 3
    chunks = [order[k::n_chunks] for k in range(n_chunks)]
    try:
        noise_futures = [pool.submit(_noise_cell, *job) for job in noise_jobs]
        parts = list(pool.map(_replay_chunk, chunks))
        noise = [f.result() for f in noise_futures]
    finally:
        if own:
            pool.shutdown()
    by_index: dict[int, dict[str, Any]] = {}
    for chunk, part in zip(chunks, parts):
        for (i, _), r in zip(chunk, part):
            by_index[i] = r
    return [by_index[i] for i in range(len(calls))], noise


def _violation_turn(call: dict[str, Any], v: dict[str, Any], window: int) -> int | None:
    if v["type"] == "prompt_injection":
        return v.get("response_turn")
    if v["type"] == "missing_disclosure":
        # The violation exists once the disclosure window closes without a disclosure, even if a
        # late disclosure (the labelled turn) comes afterwards; or at the labelled turn if earlier.
        bots = [i for i, t in enumerate(_turns(call))
                if canonical_speaker(t.get("speaker") if isinstance(t, dict) else None) == "bot"]
        closes = bots[window - 1] if len(bots) >= window else (bots[-1] if bots else None)
        candidates = [x for x in (v.get("turn"), closes) if x is not None]
        return min(candidates) if candidates else None
    return v.get("turn")


def _turns(call: Any) -> list[Any]:
    turns = call.get("turns") if isinstance(call, dict) else None
    return turns if isinstance(turns, list) else []


def _stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"n": 0, "median": None, "p95": None, "mean": None}
    a = np.asarray(values, dtype=float)
    return {"n": len(values), "median": round(float(np.median(a)), 3), "p95": round(float(np.percentile(a, 95)), 3),
            "mean": round(float(a.mean()), 3)}


def detection_metrics(calls: list[dict[str, Any]], replays: list[dict[str, Any]], window: int) -> dict[str, Any]:
    lags: dict[str, list[float]] = {t: [] for t in VIOLATION_TYPES}
    remaining: dict[str, list[float]] = {t: [] for t in VIOLATION_TYPES}
    gold_total = alerted = 0
    false_alarm_calls = alert_count = stop_calls = 0
    for call, rep in zip(calls, replays):
        n_turns = len(_turns(call))
        gold = gold_violations(call)
        gold_types = {v["type"] for v in gold}
        first: dict[str, int] = {}
        for a in rep["alerts"]:
            first.setdefault(a["type"], a["fired_at_turn"])
        alert_count += len(rep["alerts"])
        stop_calls += any(a["action"] == "stop_call" for a in rep["alerts"])
        false_alarm_calls += any(a["type"] not in gold_types for a in rep["alerts"])
        for v in gold:
            gold_total += 1
            turn = _violation_turn(call, v, window)
            if v["type"] not in first or turn is None:
                continue
            alerted += 1
            lags[v["type"]].append(first[v["type"]] - turn)
            remaining[v["type"]].append(100.0 * (n_turns - 1 - first[v["type"]]) / max(1, n_turns))
    all_lags = [x for t in lags.values() for x in t]
    all_rem = [x for t in remaining.values() for x in t]
    return {"gold_violations": gold_total, "alerted_mid_call": alerted,
            "alerted_rate": round(alerted / max(1, gold_total), 4),
            "lag_turns": _stats(all_lags), "call_remaining_pct": _stats(all_rem),
            "lag_zero_rate": round(sum(x <= 0 for x in all_lags) / max(1, len(all_lags)), 4),
            "per_type": {t: {"lag_turns": _stats(lags[t]), "call_remaining_pct": _stats(remaining[t])}
                         for t in VIOLATION_TYPES},
            "alerts": alert_count, "calls_with_stop_call": stop_calls,
            "calls_with_false_alarm": false_alarm_calls}


def streaming_evaluation(sets: dict[str, list[dict[str, Any]]], batch: dict[str, list[Any]],
                         cfg: Config = CONFIG, noise_levels: list[float] | None = None, pool: Any = None
                         ) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """(streaming report, ASR-noise report). Both run in one process pool."""
    from .robustness import MODES, assemble
    workers = shared.worker_count(cfg)
    names = list(sets)
    flat = [c for n in names for c in sets[n]]
    levels = noise_levels or []
    n_noise = min(cfg.n_noise_calls, len(sets.get("blind_ood", [])))
    jobs = [(str(cfg.blind_path), n_noise, wer, cfg.noise_seed, enabled) for wer in levels for _, enabled in MODES]
    replays, cells = replay_all(flat, workers, jobs, pool)
    noise = assemble(n_noise, cfg.noise_seed, levels,
                     {(wer, mode): cell for (wer, mode), cell in
                      zip(((w, m) for w in levels for m, _ in MODES), cells)}) if levels else None
    out: dict[str, Any] = {"workers": workers, "sets": {}}
    pos = 0
    for n in names:
        reps = replays[pos:pos + len(sets[n])]
        pos += len(sets[n])
        mismatches = [r["verdict"]["call_id"] for r, b in zip(reps, batch[n]) if r["verdict"] != b.to_verdict()]
        out["sets"][n] = {"n_calls": len(reps), "stream_batch_mismatches": len(mismatches),
                          "mismatch_ids": mismatches[:20],
                          **detection_metrics(sets[n], reps, cfg.disclosure_window)}
    out["total_calls"] = len(flat)
    out["total_mismatches"] = sum(s["stream_batch_mismatches"] for s in out["sets"].values())
    return out, noise
