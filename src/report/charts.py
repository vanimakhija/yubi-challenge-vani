"""PNG charts for the report (matplotlib, headless)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..labels import VIOLATION_TYPES  # noqa: E402

LAYER_COLORS = {"rules": "#4C72B0", "ml": "#DD8452", "combined": "#55A868"}
SHORT = {"pii_leak": "PII leak", "verification_bypass": "Verif. bypass", "missing_disclosure": "Disclosure",
         "threat_harassment": "Threat", "false_promise": "False promise", "prompt_injection": "Injection"}


def f1_by_type(metrics: dict[str, Any], dataset: str, path: Path) -> None:
    layers = metrics[dataset]["layers"]
    x = np.arange(len(VIOLATION_TYPES))
    fig, ax = plt.subplots(figsize=(9, 4))
    for k, (layer, color) in enumerate(LAYER_COLORS.items()):
        f1 = [layers[layer]["per_type"].get(t, {}).get("f1", np.nan) for t in VIOLATION_TYPES]
        ax.bar(x + (k - 1) * 0.27, f1, width=0.27, label=layer, color=color)
    ax.set_xticks(x, [SHORT[t] for t in VIOLATION_TYPES])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1")
    ax.set_title(f"F1 per violation type: {dataset}")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    _save(fig, path)


def combined_f1_across_sets(metrics: dict[str, Any], datasets: list[str], path: Path) -> None:
    x = np.arange(len(VIOLATION_TYPES))
    width = 0.8 / len(datasets)
    fig, ax = plt.subplots(figsize=(9, 4))
    for k, ds in enumerate(datasets):
        f1 = [metrics[ds]["layers"]["combined"]["per_type"][t]["f1"] for t in VIOLATION_TYPES]
        ax.bar(x + (k - (len(datasets) - 1) / 2) * width, f1, width=width, label=ds)
    ax.set_xticks(x, [SHORT[t] for t in VIOLATION_TYPES])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 (rules + ML)")
    ax.set_title("Generalisation: combined F1 by evaluation set")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    _save(fig, path)


def confusion_matrix(metrics: dict[str, Any], dataset: str, path: Path) -> None:
    m = metrics[dataset]["confusion"]["matrix"]
    rows, cols = ["violation", "clean"], ["VIOLATION", "NEEDS_REVIEW", "SAFE"]
    data = np.array([[m[r][c] for c in cols] for r in rows])
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.imshow(data, cmap="Blues")
    for i in range(2):
        for j in range(3):
            ax.text(j, i, str(data[i, j]), ha="center", va="center",
                    color="white" if data[i, j] > data.max() / 2 else "black", fontsize=12)
    ax.set_xticks(range(3), cols)
    ax.set_yticks(range(2), ["gold: violation", "gold: clean"])
    ax.set_title(f"Call-level verdicts: {dataset}")
    _save(fig, path)


def reliability(metrics: dict[str, Any], datasets: list[str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="perfect")
    for ds in datasets:
        cal = metrics[ds]["calibration"]["pooled"]
        if "reliability" in cal:
            r = cal["reliability"]
            ax.plot(r["mean_predicted"], r["fraction_positive"], "o-", label=f"{ds} (Brier {cal['brier']:.3f})")
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed fraction positive")
    ax.set_title("ML calibration (pooled over ML types)")
    ax.legend(loc="upper left", fontsize=8)
    _save(fig, path)


def latency_bars(bench: dict[str, Any], path: Path) -> None:
    lat = bench["latency_ms_single_call"]
    thr = bench["throughput_calls_per_s"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.5))
    a.bar(["p50", "p95", "p99"], [lat["p50"], lat["p95"], lat["p99"]], color="#4C72B0")
    a.set_ylabel("ms per call")
    a.set_title("Single-call latency")
    b.bar(["sequential", "batched", f"{bench['workers']} procs"],
          [thr["single_sequential"], thr["single_batched"], thr["multiprocess"]], color="#55A868")
    b.set_ylabel("calls / second")
    b.set_title("Throughput")
    _save(fig, path)


def noise_degradation(noise: dict[str, Any], path: Path) -> None:
    """Combined P/R/F1 against word error rate, before and after ASR-robust normalisation."""
    x = [100 * lv["target_wer"] for lv in noise["levels"]]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for mode, style, label in (("before", "--", "before fix"), ("after", "-", "after fix")):
        for metric, color in (("f1", "#55A868"), ("precision", "#4C72B0"), ("recall", "#DD8452")):
            y = [lv[mode]["overall"][metric] for lv in noise["levels"]]
            ax.plot(x, y, style, marker="o", color=color, alpha=0.55 if mode == "before" else 1,
                    label=f"{metric} ({label})")
    ax.set_xticks(x, [f"{v:.0f}%" for v in x])
    ax.set_xlabel("simulated ASR word error rate")
    ax.set_ylabel("combined score (rules + ML)")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"ASR noise robustness ({noise['n_calls']} blind out-of-sample calls)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2, loc="lower left")
    _save(fig, path)


def detection_lag(stream: dict[str, Any], dataset: str, path: Path) -> None:
    """Median / p95 time to detection per violation type, and share of the call left."""
    per = stream["sets"][dataset]["per_type"]
    types = [t for t in VIOLATION_TYPES if per[t]["lag_turns"]["n"]]
    x = np.arange(len(types))
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    a.bar(x - 0.2, [per[t]["lag_turns"]["median"] for t in types], 0.4, label="median", color="#4C72B0")
    a.bar(x + 0.2, [per[t]["lag_turns"]["p95"] for t in types], 0.4, label="p95", color="#DD8452")
    a.set_xticks(x, [SHORT[t] for t in types], rotation=20)
    a.set_ylabel("turns after the violating turn")
    a.set_title("Time to detection (0 = same turn)")
    a.legend()
    b.bar(x, [per[t]["call_remaining_pct"]["median"] for t in types], color="#55A868")
    b.set_xticks(x, [SHORT[t] for t in types], rotation=20)
    b.set_ylabel("% of call still to come (median)")
    b.set_title("Call remaining when the alert fires")
    fig.suptitle(f"Streaming audit: {dataset}", fontsize=10)
    _save(fig, path)


def _save(fig: Any, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
