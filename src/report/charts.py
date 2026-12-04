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


def _save(fig: Any, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
