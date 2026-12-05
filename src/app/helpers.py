"""Pure helpers for the dashboard (no Streamlit import, so they are unit-testable)."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

_SPEAKER_LINE = re.compile(r"^\s*(bot|agent|assistant|customer|caller|user|borrower)\s*[:\-]\s*(.*)$", re.I)


def parse_transcript(text: str) -> list[dict[str, Any]]:
    """Parse pasted text into turns.

    Accepts either JSON (a call object with "turns", or a list of turns) or
    plain lines like "Bot: Hello..." / "Customer: Hi". A line without a
    speaker prefix continues the previous turn.
    """
    text = (text or "").strip()
    if not text:
        return []
    if text[0] in "[{":
        try:
            data = json.loads(text)
            turns = data.get("turns", []) if isinstance(data, dict) else data
            return [t for t in turns if isinstance(t, dict)]
        except json.JSONDecodeError:
            pass
    turns: list[dict[str, Any]] = []
    for line in text.splitlines():
        m = _SPEAKER_LINE.match(line)
        if m:
            turns.append({"turn": len(turns), "speaker": m.group(1).lower(), "text": m.group(2).strip()})
        elif line.strip() and turns:
            turns[-1]["text"] += " " + line.strip()
        elif line.strip():
            turns.append({"turn": 0, "speaker": "bot", "text": line.strip()})
    return turns


def highlight(text: str, evidences: list[str]) -> str:
    """HTML-escape `text` and wrap each evidence substring in <mark>."""
    escaped = html.escape(text or "")
    for ev in sorted({e for e in evidences if e and e in (text or "")}, key=len, reverse=True):
        escaped = escaped.replace(html.escape(ev), f"<mark>{html.escape(ev)}</mark>")
    return escaped


def load_verdicts(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


SEVERITIES = ("critical", "high", "medium")


def flagged_rows(verdicts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One table row per call: id, verdict, severity, types, risk, number of flags."""
    return [{"call_id": v["call_id"], "verdict": v["verdict"], "severity": v.get("severity") or "",
             "types": ", ".join(sorted({x["type"] for x in v["violations"]})),
             "layers": ", ".join(sorted({x["layer"] for x in v["violations"]})),
             "ml_risk_score": v["ml_risk_score"], "flags": len(v["violations"])} for v in verdicts]


def filter_rows(rows: list[dict[str, Any]], verdicts: list[str], types: list[str],
                severities: list[str]) -> list[dict[str, Any]]:
    """Rows matching the verdict filter, any of the types (if given) and any of the severities (if given)."""
    out = [r for r in rows if r["verdict"] in verdicts]
    if types:
        out = [r for r in out if any(t in r["types"].split(", ") for t in types)]
    if severities:
        out = [r for r in out if r["severity"] in severities]
    return out


def replay_frames(turns: list[dict[str, Any]], alerts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per turn: the turn, alerts that fired on it, and whether a stop_call signal has been emitted so far."""
    frames, stopped = [], False
    for i, t in enumerate(turns):
        fired = [a for a in alerts if a["fired_at_turn"] == i]
        stopped = stopped or any(a["action"] == "stop_call" for a in fired)
        frames.append({"turn": i, "speaker": t.get("speaker") if isinstance(t, dict) else None,
                       "text": (t.get("text") if isinstance(t, dict) else str(t)) or "", "alerts": fired,
                       "stopped": stopped})
    return frames
