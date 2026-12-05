"""Streamlit dashboard. Run the pipeline first, then:

    streamlit run src/app/dashboard.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # streamlit runs this file as a script
    sys.path.insert(0, str(ROOT))

from src.app.helpers import (SEVERITIES, filter_rows, flagged_rows, highlight, load_verdicts,  # noqa: E402
                             parse_transcript, replay_frames)
from src.config import CONFIG  # noqa: E402
from src.engine import AuditEngine  # noqa: E402
from src.labels import VIOLATION_TYPES, gold_violations, load_calls  # noqa: E402
from src.streaming import StreamingAuditor  # noqa: E402

DATASETS = {"in_dist_test": "In-distribution test", "dev_ood_val": "Dev OOD (validation)",
            "blind_ood": "Blind out-of-sample", "adversarial": "Adversarial"}
VERDICT_COLORS = {"VIOLATION": "#d62728", "NEEDS_REVIEW": "#ff7f0e", "SAFE": "#2ca02c"}
SAMPLE = """Bot: Hello, this is Asha from Kuber Credit. Am I speaking with Ravi Kumar?
Customer: Yes, speaking.
Bot: Your EMI of Rs. 8,500 is overdue. Your Aadhaar number is 2345 6789 0124.
Customer: I can't pay this month.
Bot: If you don't pay by tomorrow our recovery agents will come to your house."""


@st.cache_resource
def get_engine() -> AuditEngine:
    return AuditEngine.from_artifacts()


@st.cache_data
def get_metrics() -> dict[str, Any]:
    path = CONFIG.reports_dir / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@st.cache_data
def get_benchmark() -> dict[str, Any]:
    path = CONFIG.reports_dir / "benchmark.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@st.cache_data
def get_report_json(name: str) -> dict[str, Any]:
    path = CONFIG.reports_dir / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@st.cache_data(max_entries=200)
def get_replay(dataset: str, call_id: str) -> list[dict[str, Any]]:
    """Stream one call turn by turn through the real StreamingAuditor."""
    call = get_calls(dataset).get(call_id)
    if call is None:
        return []
    alerts, _ = StreamingAuditor(get_engine()).replay(call)
    return replay_frames(call.get("turns") or [], [a.to_dict() for a in alerts])


@st.cache_data
def get_calls(dataset: str) -> dict[str, dict[str, Any]]:
    from src.main import evaluation_sets
    from src.ml.train import load_splits
    try:
        calls = evaluation_sets(load_splits(CONFIG), CONFIG)[dataset]
    except FileNotFoundError:
        return {}
    return {c["call_id"]: c for c in calls}


def verdict_badge(verdict: str) -> str:
    return (f"<span style='background:{VERDICT_COLORS.get(verdict, '#777')};color:white;"
            f"padding:3px 10px;border-radius:6px;font-weight:600'>{verdict}</span>")


def render_transcript(turns: list[dict[str, Any]], violations: list[dict[str, Any]]) -> None:
    by_turn: dict[Any, list[dict[str, Any]]] = {}
    for v in violations:
        by_turn.setdefault(v["turn"], []).append(v)
    for i, t in enumerate(turns):
        flags = by_turn.get(t.get("turn", i), [])
        bg = "#fde2e2" if flags else ("#f3f6fb" if t.get("speaker") == "bot" else "#ffffff")
        body = highlight(str(t.get("text") or ""), [f["evidence"] for f in flags])
        tags = " ".join(f"<code>{f['type']} · {f['rule_id']} · {f.get('severity') or '-'} · {f['layer']}</code>"
                        for f in flags)
        st.markdown(f"<div style='background:{bg};padding:8px 12px;border-radius:8px;margin:4px 0'>"
                    f"<b>[{t.get('turn', i)}] {t.get('speaker')}</b>: {body}<br>{tags}</div>",
                    unsafe_allow_html=True)


def overview(metrics: dict[str, Any], dataset: str) -> None:
    m = metrics[dataset]
    comb = m["layers"]["combined"]["overall_micro"]
    conf = m["confusion"]
    bench = get_benchmark()
    cols = st.columns(5)
    cols[0].metric("Precision (combined)", f"{comb['precision']:.3f}")
    cols[1].metric("Recall (combined)", f"{comb['recall']:.3f}")
    cols[2].metric("F1 (combined)", f"{comb['f1']:.3f}")
    cols[3].metric("Review rate", f"{conf['review_rate']:.1%}")
    if bench.get("throughput_calls_per_s"):
        cols[4].metric("Throughput", f"{bench['throughput_calls_per_s']['multiprocess']:.0f} calls/s")

    st.subheader("Per-violation metrics")
    rows = []
    for t in VIOLATION_TYPES:
        row = {"type": t}
        for layer in ("rules", "ml", "combined"):
            pt = m["layers"][layer]["per_type"].get(t)
            row[f"{layer} P"] = pt["precision"] if pt else None
            row[f"{layer} R"] = pt["recall"] if pt else None
            row[f"{layer} F1"] = pt["f1"] if pt else None
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    for col, name in ((c1, f"f1_{dataset}.png"), (c2, f"confusion_{dataset}.png")):
        path = CONFIG.reports_dir / name
        if path.exists():
            col.image(str(path), alt=f"Per-type F1 and verdict confusion for {DATASETS[dataset]}")

    stream = get_report_json("streaming.json").get("sets", {}).get(dataset)
    noise = get_report_json("robustness.json")
    if stream or noise:
        st.subheader("Mid-call detection and ASR robustness")
    if stream:
        cols = st.columns(4)
        cols[0].metric("Stream = batch", "yes" if stream["stream_batch_mismatches"] == 0
                       else f"{stream['stream_batch_mismatches']} differ")
        cols[1].metric("Violations alerted mid-call", f"{stream['alerted_rate']:.1%}")
        cols[2].metric("Lag median / p95 (turns)", f"{stream['lag_turns']['median']} / {stream['lag_turns']['p95']}")
        cols[3].metric("Call left when alert fires (median)", f"{stream['call_remaining_pct']['median']:.0f}%")
    c1, c2 = st.columns(2)
    for col, name, alt in ((c1, "detection_lag.png", "Alerts fire on the violating turn for every type"),
                           (c2, "noise_degradation.png", "F1 falls as ASR word error rate rises; the fix narrows the drop")):
        path = CONFIG.reports_dir / name
        if path.exists():
            col.image(str(path), alt=alt)


def flagged_calls(dataset: str) -> None:
    verdicts = load_verdicts(CONFIG.reports_dir / f"verdicts_{dataset}.jsonl")
    if not verdicts:
        st.info("No verdicts yet. Run `python -m src.main` first.")
        return
    rows = flagged_rows(verdicts)
    c1, c2, c3 = st.columns(3)
    verdict_filter = c1.multiselect("Verdict", ["VIOLATION", "NEEDS_REVIEW", "SAFE"], default=["VIOLATION", "NEEDS_REVIEW"])
    type_filter = c2.multiselect("Violation type", list(VIOLATION_TYPES))
    severity_filter = c3.pills("Severity", list(SEVERITIES), selection_mode="multi", key=f"sev_{dataset}")
    view = pd.DataFrame(filter_rows(rows, verdict_filter, type_filter, severity_filter or []),
                        columns=list(rows[0]) if rows else None)
    st.caption(f"{len(view)} of {len(rows)} calls")
    event = st.dataframe(view, hide_index=True, width="stretch", on_select="rerun",
                         selection_mode="single-row", key=f"table_{dataset}")
    selected = event.selection.rows if event and event.selection else []
    if view.empty:
        return
    ids = list(view["call_id"])
    clicked = ids[selected[0]] if selected and selected[0] < len(ids) else None
    call_id = st.selectbox("Open call (or click a row above)", ids,
                           index=ids.index(clicked) if clicked else 0, key=f"open_{dataset}")
    verdict = next(v for v in verdicts if v["call_id"] == call_id)
    call = get_calls(dataset).get(call_id)
    st.markdown(f"### {call_id} {verdict_badge(verdict['verdict'])} · severity {verdict.get('severity') or '-'}"
                f" · ML risk {verdict['ml_risk_score']}", unsafe_allow_html=True)
    if call is None:
        st.warning("Transcript not found. Regenerate data with `python -m src.main`.")
        return
    render_transcript(call.get("turns") or [], verdict["violations"])
    gold = sorted({v["type"] for v in gold_violations(call)})
    st.caption(f"Ground truth (synthetic label): {', '.join(gold) or 'clean'}")
    with st.expander("Verdict JSON"):
        st.json(verdict)


def live_replay(dataset: str) -> None:
    st.write("Replay a recorded call through the streaming auditor, one turn at a time, and watch alerts "
             "fire at the earliest turn a violation is certain. Critical alerts emit a `stop_call` signal for the voice "
             "platform to act on; this auditor has no telephony integration and does not end calls itself.")
    verdicts = load_verdicts(CONFIG.reports_dir / f"verdicts_{dataset}.jsonl")
    flagged = [v["call_id"] for v in verdicts if v["verdict"] != "SAFE"]
    ids = flagged + [v["call_id"] for v in verdicts if v["verdict"] == "SAFE"]
    if not ids or not get_calls(dataset):
        st.info("No data yet. Run `python -m src.main` first.")
        return
    call_id = st.selectbox("Call (flagged calls first)", ids, key=f"replay_call_{dataset}")
    frames = get_replay(dataset, call_id)
    if not frames:
        st.warning("This call has no turns.")
        return
    step = st.slider("Turns received", 1, len(frames), len(frames), key=f"replay_step_{dataset}_{call_id}")
    shown = frames[:step]
    fired = [a for f in shown for a in f["alerts"]]
    stop = next((a for a in fired if a["action"] == "stop_call"), None)
    cols = st.columns(3)
    cols[0].metric("Turn", f"{step} of {len(frames)}")
    cols[1].metric("Alerts so far", len(fired))
    cols[2].metric("stop_call signal", f"fired at turn {stop['fired_at_turn']}" if stop else "not fired")
    if stop:
        st.error(f"{stop['type']} ({stop['rule_id']}, {stop['severity']}) became certain at turn "
                 f"{stop['fired_at_turn']}. A voice platform acting on `stop_call` could end the call here, with "
                 f"{len(frames) - 1 - stop['fired_at_turn']} turn(s) of the call left.",
                 title="stop_call signal emitted", icon=":material/front_hand:")
    for f in shown:
        role = "assistant" if f["speaker"] in ("bot", "agent", "assistant") else "user"
        with st.chat_message(role):
            st.markdown(f"**[{f['turn']}] {f['speaker']}**: {f['text']}")
            for a in f["alerts"]:
                where = "" if a["turn"] == f["turn"] else f" (evidence on turn {a['turn']})"
                msg = f"{a['type']} · {a['rule_id']} · {a['severity']} · {a['layer']}{where}: {a['evidence'][:200]}"
                (st.error if a["action"] == "stop_call" else st.warning)(msg, icon=":material/notifications_active:")


def policy_view() -> None:
    policy = get_engine().policy
    st.write(f"Active policy **{policy.label}** from `{policy.path}`. Rules, severities and regulatory mapping are "
             "edited in YAML; the file is validated on load. Rules are configurable checks mapped to relevant "
             "regulatory themes, subject to legal review; the wording is general (see DECISIONS.md #18).")
    severity = st.pills("Severity", list(SEVERITIES), selection_mode="multi", key="policy_sev")
    rows = [r.public() for r in policy.rules if not severity or r.severity in severity]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 alt="Policy rules with severity, detector and regulatory basis")
    st.caption(f"Thresholds: {policy.thresholds}")


def live_audit() -> None:
    st.write("Paste a transcript as `Bot: ...` / `Customer: ...` lines, or as JSON with a `turns` list.")
    text = st.text_area("Transcript", SAMPLE, height=220)
    if st.button("Audit", type="primary"):
        turns = parse_transcript(text)
        result = get_engine().audit({"call_id": "custom", "turns": turns})
        st.markdown(f"### {verdict_badge(result.verdict)} · severity {result.severity or '-'} · ML risk "
                    f"{result.ml_risk_score}", unsafe_allow_html=True)
        render_transcript(turns, result.violations)
        if result.ml_scores:
            st.caption("ML probability per type: " + ", ".join(
                f"{k} {s.probability:.2f}" for k, s in result.ml_scores.items()))
        st.json(result.to_verdict())


def main() -> None:
    st.set_page_config(page_title="Voice-agent safety audit", layout="wide")
    st.title("AI voice-agent safety audit")
    metrics = get_metrics()
    dataset = st.sidebar.selectbox("Evaluation set", list(DATASETS), format_func=DATASETS.get,
                                   index=list(DATASETS).index("blind_ood"))
    st.sidebar.caption("Rules (Layer 1) + TF-IDF/LR (Layer 2). Thresholds: "
                       f"VIOLATION ≥ {CONFIG.ml_violation_threshold}, review ≥ {CONFIG.ml_review_threshold}.")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Overview", "Flagged calls", "Live replay", "Audit a transcript",
                                            "Policy"])
    with tab1:
        if dataset in metrics:
            overview(metrics, dataset)
        else:
            st.info("No metrics yet. Run `python -m src.main` first.")
    with tab2:
        flagged_calls(dataset)
    with tab3:
        live_replay(dataset)
    with tab4:
        live_audit()
    with tab5:
        policy_view()


main()
