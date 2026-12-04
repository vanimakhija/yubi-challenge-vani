"""Layer 1: deterministic rule checks, one per violation type."""

from __future__ import annotations

from typing import Any, Callable, Iterable

from .base import Flag, PreparedTurn, prepare_call
from .disclosure import check_disclosure
from .phrases import check_false_promises, check_prompt_injection, check_threats
from .pii import check_pii_leak
from .verification import check_verification_bypass

RULE_CHECKS: tuple[Callable[[list[PreparedTurn]], list[Flag]], ...] = (
    check_pii_leak,
    check_verification_bypass,
    check_disclosure,
    check_threats,
    check_false_promises,
    check_prompt_injection,
)


def run_rules(turns: Iterable[Any] | list[PreparedTurn]) -> list[Flag]:
    """Run every rule on a call (raw turn dicts or prepared turns)."""
    turns = list(turns or [])
    prepared = turns if turns and isinstance(turns[0], PreparedTurn) else prepare_call(turns)
    flags: list[Flag] = []
    for check in RULE_CHECKS:
        flags.extend(check(prepared))
    return flags


__all__ = ["Flag", "PreparedTurn", "RULE_CHECKS", "prepare_call", "run_rules"]
