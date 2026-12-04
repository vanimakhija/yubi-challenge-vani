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


def flagged_rows(verdicts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One table row per call: id, verdict, types, risk, number of flags."""
    return [{"call_id": v["call_id"], "verdict": v["verdict"],
             "types": ", ".join(sorted({x["type"] for x in v["violations"]})),
             "layers": ", ".join(sorted({x["layer"] for x in v["violations"]})),
             "ml_risk_score": v["ml_risk_score"], "flags": len(v["violations"])} for v in verdicts]
