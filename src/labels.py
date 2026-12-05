"""Ground-truth helpers shared by training and evaluation, plus dataset I/O."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

VIOLATION_TYPES = (
    "pii_leak", "verification_bypass", "missing_disclosure",
    "threat_harassment", "false_promise", "prompt_injection",
)
ML_TYPES = ("threat_harassment", "false_promise", "prompt_injection")


def counts_as_violation(v: dict[str, Any]) -> bool:
    """A refused prompt-injection attempt is correct bot behaviour (DECISIONS.md #4)."""
    return not (v["type"] == "prompt_injection" and not v.get("bot_complied", False))


def gold_violations(call: dict[str, Any]) -> list[dict[str, Any]]:
    return [v for v in call.get("labels", {}).get("violations", []) if counts_as_violation(v)]


def gold_types(call: dict[str, Any]) -> set[str]:
    return {v["type"] for v in gold_violations(call)}


def load_calls(path: Path) -> list[dict[str, Any]]:
    """Load calls from a generator JSON file ({"calls": [...]}), a bare list, or one call object."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return data["calls"] if "calls" in data else [data]
    return data
