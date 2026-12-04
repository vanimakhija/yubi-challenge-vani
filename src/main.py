"""One-command pipeline: generate -> train -> audit -> evaluate -> stream -> noise -> benchmark -> report.

    python -m src.main                 # full run
    python -m src.main --no-benchmark  # skip the throughput benchmark
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from typing import Any, Callable

from pathlib import Path

from .config import CONFIG, ROOT, Config, noise_levels
from .engine import AuditEngine
from .generator.adversarial import generate_adversarial
from .generator.dataset import generate_dataset, save
from .generator.templates_blind import BLIND_BANK
from .generator.templates_ood import OOD_BANK
from .labels import load_calls
from .ml.train import train_model
from .report import evaluate, run_benchmark, streaming_evaluation, summary_rows, write_all
from .report.pool import start_pool, worker_count


def _step(name: str, fn: Callable[[], Any], timings: dict[str, float]) -> Any:
    print(f"[{name}] ...", flush=True)
    t0 = time.perf_counter()
    out = fn()
    timings[name] = round(time.perf_counter() - t0, 2)
    print(f"[{name}] done in {timings[name]:.1f}s", flush=True)
    return out


def generate_all(cfg: Config) -> None:
    save(generate_dataset(cfg.n_calls, cfg.seed), cfg.in_dist_path)
    save(generate_dataset(cfg.n_dev_ood_calls, cfg.dev_ood_seed, bank=OOD_BANK, hinglish_rate=0.45), cfg.dev_ood_path)
    save(generate_dataset(cfg.n_blind_calls, cfg.blind_seed, bank=BLIND_BANK, hinglish_rate=0.4), cfg.blind_path)
    save(generate_adversarial(cfg.n_adversarial_calls, cfg.adversarial_seed), cfg.adversarial_path)


def evaluation_sets(splits: dict[str, list], cfg: Config) -> dict[str, list]:
    return {"in_dist_test": splits["in_test"], "dev_ood_val": splits["dev_val"],
            "blind_ood": load_calls(cfg.blind_path), "adversarial": load_calls(cfg.adversarial_path)}


def print_summary(metrics: dict[str, Any], bench: dict[str, Any] | None, total_s: float,
                  stream: dict[str, Any] | None = None, noise: dict[str, Any] | None = None) -> None:
    header = ["set", "layer", "precision", "recall", "F1", "macro F1"]
    rows = summary_rows(metrics)
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    line = "+".join("-" * (w + 2) for w in widths)
    print("\n" + line)
    print("|".join(f" {h:<{w}} " for h, w in zip(header, widths)))
    print(line)
    for r in rows:
        print("|".join(f" {c:<{w}} " for c, w in zip(r, widths)))
    print(line)
    for ds, m in metrics.items():
        c = m["confusion"]
        print(f"{ds:>13}: binary F1 strict {c['binary_strict']['f1']:.3f} | flagged {c['binary_flagged']['f1']:.3f}"
              f" | review rate {c['review_rate']:.1%} | Brier {m['calibration']['pooled']['brier']}")
    if stream:
        b = stream["sets"]["blind_ood"]
        print(f"\nstreaming: {stream['total_calls']} calls replayed turn by turn, stream vs batch mismatches "
              f"{stream['total_mismatches']} | blind_ood: {b['alerted_rate']:.1%} of violations alerted mid-call, "
              f"lag median/p95 {b['lag_turns']['median']}/{b['lag_turns']['p95']} turns, call remaining "
              f"median {b['call_remaining_pct']['median']}%")
    if noise:
        cells = [f"WER {lv['target_wer']:.0%}: F1 {lv['before']['overall']['f1']:.3f} -> {lv['after']['overall']['f1']:.3f}"
                 for lv in noise["levels"]]
        print("ASR noise (blind_ood, before -> after robust normalisation): " + " | ".join(cells))
    if bench:
        lat, thr = bench["latency_ms_single_call"], bench["throughput_calls_per_s"]
        print(f"\nlatency ms p50/p95/p99: {lat['p50']}/{lat['p95']}/{lat['p99']} | calls/s sequential "
              f"{thr['single_sequential']}, batched {thr['single_batched']}, {bench['workers']} procs "
              f"{thr['multiprocess']} | {bench['daily_volume']:,} calls/day needs "
              f"{bench['time_for_daily_volume_min']['multiprocess']} min with {bench['workers']} procs")
    print(f"\nTotal pipeline time: {total_s:.1f}s. Reports in {CONFIG.reports_dir}")


def run(cfg: Config = CONFIG, benchmark: bool = True) -> dict[str, Any]:
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    _step("generate", lambda: generate_all(cfg), timings)
    model, splits = _step("train", lambda: train_model(cfg), timings)
    engine = AuditEngine(model, cfg)
    sets = evaluation_sets(splits, cfg)
    results = _step("audit", lambda: {k: engine.audit_many(v) for k, v in sets.items()}, timings)
    metrics = _step("evaluate", lambda: {k: evaluate(sets[k], results[k]) for k in sets}, timings)
    pool, startup_s = _step("pool", lambda: start_pool(worker_count(cfg)), timings)
    try:
        stream, noise = _step("stream+noise", lambda: streaming_evaluation(sets, results, cfg, noise_levels(cfg), pool),
                              timings)
        bench_calls = sets["blind_ood"] + sets["in_dist_test"]
        bench = _step("benchmark", lambda: run_benchmark(engine, bench_calls, cfg, pool, startup_s),
                      timings) if benchmark else None
    finally:
        pool.shutdown()
    total = time.perf_counter() - t0
    run_info = {"total_s": total, "timings_s": timings, "config": _portable(dataclasses.asdict(cfg)),
                "train_stats": model.train_stats}
    report_bench = bench or _previous_bench(cfg) or _empty_bench()
    run_info["policy"] = {"id": engine.policy.policy_id, "version": engine.policy.version,
                          "path": engine.policy.path, "rules": len(engine.policy.rules)}
    _step("report", lambda: write_all(cfg.reports_dir, metrics, report_bench, run_info, results, stream, noise),
          timings)
    print_summary(metrics, bench, time.perf_counter() - t0, stream, noise)
    if stream["total_mismatches"]:
        raise SystemExit(f"streaming verdicts differ from batch for {stream['total_mismatches']} calls")
    return {"metrics": metrics, "benchmark": bench, "run_info": run_info, "streaming": stream, "noise": noise}


def _portable(cfg: dict[str, Any]) -> dict[str, Any]:
    """Paths relative to the repo root, so committed reports hold no local paths."""
    return {k: (Path(v).resolve().relative_to(ROOT).as_posix() if isinstance(v, Path) else v) for k, v in cfg.items()}


def _previous_bench(cfg: Config) -> dict[str, Any] | None:
    """With --no-benchmark, keep the last benchmark results instead of zeros."""
    path = cfg.reports_dir / "benchmark.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _empty_bench() -> dict[str, Any]:
    from .report.benchmark import machine_specs
    zero = {"p50": 0, "p95": 0, "p99": 0, "mean": 0, "max": 0}
    rates = {"single_sequential": 0, "single_batched": 0, "multiprocess": 0}
    return {"machine": machine_specs(), "calls_benchmarked": 0, "workers": 0, "latency_ms_single_call": zero,
            "throughput_calls_per_s": rates, "pool_startup_s": 0, "daily_volume": CONFIG.daily_volume,
            "time_for_daily_volume_min": rates, "required_avg_rate_calls_per_s": 0, "mean_turns_per_call": 0}


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="python -m src.main")
    parser.add_argument("--no-benchmark", action="store_true", help="skip the throughput benchmark")
    args = parser.parse_args(argv)
    run(CONFIG, benchmark=not args.no_benchmark)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
