"""Streaming evaluation: replay every evaluation call turn by turn, check the final streaming
verdict equals the batch verdict, and measure time to detection.

Time to detection, for each gold violation the stream alerted on:
* lag (turns)      = turn at which the alert fired - turn of the violation.
                     For a missing disclosure the violation's turn is the bot turn that closes the
                     disclosure window (or the labelled turn, if earlier): the moment it exists.
* call remaining   = share of the call's turns still to come when the alert fired, i.e. how much
                     of a bad call a kill switch would have prevented.

Replays run in a spawn-based process pool (each worker loads the model once), because streaming
scores every turn separately and is ~5x more work than a batch audit.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from typing import Any

import numpy as np

from ..config import CONFIG, Config
from ..engine import AuditEngine
from ..labels import VIOLATION_TYPES, gold_violations
from ..rules.base import canonical_speaker

_STREAM: Any = None


def _init_worker() -> None:
    global _STREAM
    from ..streaming import StreamingAuditor
    _STREAM = StreamingAuditor(AuditEngine.from_artifacts())


def _replay_chunk(chunk: list[tuple[int, Any]]) -> list[dict[str, Any]]:
    out = []
    for index, call in chunk:
        alerts, result = _STREAM.replay(call, index)
        out.append({"verdict": result.to_verdict(), "alerts": [a.to_dict() for a in alerts]})
    return out


def replay_all(calls: list[Any], workers: int) -> list[dict[str, Any]]:
    indexed = list(enumerate(calls))
    if workers <= 1:
        _init_worker()
        return _replay_chunk(indexed)
    # long calls first, round-robin, so chunks take similar time
    order = sorted(indexed, key=lambda ic: -len(_turns(ic[1])))
    n_chunks = workers * 4
    chunks = [order[k::n_chunks] for k in range(n_chunks)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=_init_worker) as pool:
        parts = list(pool.map(_replay_chunk, chunks))
    by_index: dict[int, dict[str, Any]] = {}
    for chunk, part in zip(chunks, parts):
        for (i, _), r in zip(chunk, part):
            by_index[i] = r
    return [by_index[i] for i in range(len(calls))]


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
                         cfg: Config = CONFIG) -> dict[str, Any]:
    workers = cfg.benchmark_workers or os.cpu_count() or 1
    names = list(sets)
    flat = [c for n in names for c in sets[n]]
    replays = replay_all(flat, workers)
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
    return out
