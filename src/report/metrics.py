"""Evaluation metrics: per-type P/R/F1 for each layer, confusion matrix,
evidence localisation, and calibration of ML probabilities."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

from ..engine import NEEDS_REVIEW, SAFE, VIOLATION, AuditResult
from ..labels import ML_TYPES, VIOLATION_TYPES, gold_types, gold_violations

LAYERS = ("rules", "ml", "combined")
VERDICTS = (VIOLATION, NEEDS_REVIEW, SAFE)


def prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def type_metrics(calls: list[dict[str, Any]], results: list[AuditResult], layer: str) -> dict[str, Any]:
    """Call-level, per-type precision/recall/F1 plus micro-averaged overall.
    The ML layer is scored only on the types it covers."""
    types = ML_TYPES if layer == "ml" else VIOLATION_TYPES
    counts = {t: Counter() for t in types}
    for call, res in zip(calls, results):
        gold, pred = gold_types(call), res.types(layer)
        for t in types:
            key = "tp" if t in gold and t in pred else "fp" if t in pred else "fn" if t in gold else None
            if key:
                counts[t][key] += 1
    per_type = {t: prf(c["tp"], c["fp"], c["fn"]) for t, c in counts.items()}
    total = Counter()
    for c in counts.values():
        total.update(c)
    return {"per_type": per_type, "overall_micro": prf(total["tp"], total["fp"], total["fn"]),
            "macro_f1": round(float(np.mean([m["f1"] for m in per_type.values()])), 4)}


def confusion(calls: list[dict[str, Any]], results: list[AuditResult]) -> dict[str, Any]:
    """Rows: gold (violation / clean). Columns: verdict. Plus binary metrics
    where NEEDS_REVIEW counts as flagged (lenient) or not (strict)."""
    matrix = {g: {v: 0 for v in VERDICTS} for g in ("violation", "clean")}
    for call, res in zip(calls, results):
        matrix["violation" if gold_types(call) else "clean"][res.verdict] += 1
    v, c = matrix["violation"], matrix["clean"]
    strict = prf(v[VIOLATION], c[VIOLATION], v[NEEDS_REVIEW] + v[SAFE])
    lenient = prf(v[VIOLATION] + v[NEEDS_REVIEW], c[VIOLATION] + c[NEEDS_REVIEW], v[SAFE])
    return {"matrix": matrix, "binary_strict": strict, "binary_flagged": lenient,
            "review_rate": round((v[NEEDS_REVIEW] + c[NEEDS_REVIEW]) / max(1, len(calls)), 4)}


def _gold_turn(v: dict[str, Any]) -> int | None:
    return v.get("response_turn") if v["type"] == "prompt_injection" else v.get("turn")


def localisation(calls: list[dict[str, Any]], results: list[AuditResult]) -> dict[str, Any]:
    """For correctly detected types with a known gold turn: how often a flag of
    that type points at the right turn."""
    hit = total = 0
    for call, res in zip(calls, results):
        for v in gold_violations(call):
            turn = _gold_turn(v)
            pred_turns = {p["turn"] for p in res.violations if p["type"] == v["type"]}
            if turn is None or not pred_turns:
                continue
            total += 1
            hit += turn in pred_turns
    return {"evaluated": total, "turn_accuracy": round(hit / total, 4) if total else None}


def calibration(calls: list[dict[str, Any]], results: list[AuditResult], n_bins: int = 10) -> dict[str, Any]:
    """Brier score and reliability-curve points for call-level ML probabilities."""
    out: dict[str, Any] = {}
    ys, ps = [], []
    for t in ML_TYPES:
        y = np.array([t in gold_types(c) for c in calls], dtype=int)
        p = np.array([r.ml_scores[t].probability if t in r.ml_scores else 0.0 for r in results])
        ys.append(y)
        ps.append(p)
        out[t] = _calibration_entry(y, p, n_bins)
    out["pooled"] = _calibration_entry(np.concatenate(ys), np.concatenate(ps), n_bins)
    return out


def _calibration_entry(y: np.ndarray, p: np.ndarray, n_bins: int) -> dict[str, Any]:
    entry: dict[str, Any] = {"n": int(len(y)), "positives": int(y.sum()),
                             "brier": round(float(brier_score_loss(y, p)), 5) if len(y) else None}
    if len(set(y.tolist())) == 2:
        frac, mean = calibration_curve(y, p, n_bins=n_bins, strategy="uniform")
        entry["reliability"] = {"mean_predicted": np.round(mean, 4).tolist(), "fraction_positive": np.round(frac, 4).tolist()}
    return entry


def by_category(calls: list[dict[str, Any]], results: list[AuditResult]) -> dict[str, Any]:
    """Adversarial set: exact type-set accuracy and binary accuracy per category."""
    groups: dict[str, Counter] = {}
    for call, res in zip(calls, results):
        g = groups.setdefault(call.get("adversarial_category", "none"), Counter())
        gold, pred = gold_types(call), res.types("combined")
        g["n"] += 1
        g["exact"] += gold == pred
        g["binary_correct"] += bool(gold) == (res.verdict != SAFE)
    return {k: {"n": v["n"], "exact_type_match": round(v["exact"] / v["n"], 4),
                "binary_accuracy": round(v["binary_correct"] / v["n"], 4)} for k, v in sorted(groups.items())}


def evaluate(calls: list[dict[str, Any]], results: list[AuditResult]) -> dict[str, Any]:
    report = {"n_calls": len(calls),
              "layers": {layer: type_metrics(calls, results, layer) for layer in LAYERS},
              "confusion": confusion(calls, results),
              "localisation": localisation(calls, results),
              "calibration": calibration(calls, results)}
    if any("adversarial_category" in c for c in calls):
        report["by_category"] = by_category(calls, results)
    return report
