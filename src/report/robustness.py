"""ASR-noise sweep: the full detector (rules + ML) at several word error rates, with the
ASR-robust normalisation off ("before") and on ("after")."""

from __future__ import annotations

from typing import Any

from ..engine import AuditEngine
from ..noise import corrupt_calls, measured_wer
from ..preprocess import robustness
from .metrics import confusion, type_metrics


MODES = (("before", False), ("after", True))


def noise_level(engine: AuditEngine, calls: list[dict[str, Any]], wer: float, seed: int,
                enabled: bool) -> dict[str, Any]:
    """Corrupt `calls` at one WER and audit them with ASR repairs on or off."""
    noisy = corrupt_calls(calls, wer, seed)
    with robustness(enabled):
        results = engine.audit_many(noisy)
    comb = type_metrics(noisy, results, "combined")
    return {"measured_wer": measured_wer(noisy), "overall": comb["overall_micro"],
            "per_type_f1": {t: m["f1"] for t, m in comb["per_type"].items()},
            "binary_strict_f1": confusion(noisy, results)["binary_strict"]["f1"]}


def assemble(n_calls: int, seed: int, levels: list[float], cells: dict[tuple[float, str], dict[str, Any]]
             ) -> dict[str, Any]:
    out: dict[str, Any] = {"n_calls": n_calls, "seed": seed, "levels": []}
    for wer in levels:
        entry: dict[str, Any] = {"target_wer": wer, "measured_wer": cells[(wer, "after")]["measured_wer"]}
        for mode, _ in MODES:
            entry[mode] = {k: v for k, v in cells[(wer, mode)].items() if k != "measured_wer"}
        out["levels"].append(entry)
    return out


def noise_sweep(engine: AuditEngine, calls: list[dict[str, Any]], levels: list[float], seed: int) -> dict[str, Any]:
    """Sequential sweep (the pipeline runs the same cells in parallel, see report/streaming.py)."""
    cells = {(wer, mode): noise_level(engine, calls, wer, seed, enabled) for wer in levels for mode, enabled in MODES}
    return assemble(len(calls), seed, levels, cells)
