"""ASR-noise sweep: the full detector (rules + ML) at several word error rates, with the
ASR-robust normalisation off ("before") and on ("after")."""

from __future__ import annotations

from typing import Any

from ..engine import AuditEngine
from ..noise import corrupt_calls, measured_wer
from ..preprocess import robustness
from .metrics import confusion, type_metrics


def noise_sweep(engine: AuditEngine, calls: list[dict[str, Any]], levels: list[float], seed: int) -> dict[str, Any]:
    out: dict[str, Any] = {"n_calls": len(calls), "seed": seed, "levels": []}
    for wer in levels:
        noisy = corrupt_calls(calls, wer, seed)
        entry: dict[str, Any] = {"target_wer": wer, "measured_wer": measured_wer(noisy)}
        for mode, enabled in (("before", False), ("after", True)):
            with robustness(enabled):
                results = engine.audit_many(noisy)
            comb = type_metrics(noisy, results, "combined")
            entry[mode] = {"overall": comb["overall_micro"],
                           "per_type_f1": {t: m["f1"] for t, m in comb["per_type"].items()},
                           "binary_strict_f1": confusion(noisy, results)["binary_strict"]["f1"]}
        out["levels"].append(entry)
    return out
