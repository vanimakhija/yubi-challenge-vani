"""Layer 1: deterministic rule checks. Definitions, severities and patterns come from the policy file."""

from __future__ import annotations

from typing import Any, Iterable

from ..policy import Policy, active_policy
from .base import Flag, PreparedTurn, prepare_call
from .disclosure import check_disclosure
from .phrases import check_call_window, check_false_promises, check_phrase_rules, check_prompt_injection, check_threats
from .pii import check_pii_leak
from .verification import check_verification_bypass


def run_rules(turns: Iterable[Any] | list[PreparedTurn], policy: Policy | None = None,
              meta: dict[str, Any] | None = None) -> list[Flag]:
    """Run every enabled rule on a call (raw turn dicts or prepared turns).

    Order (it fixes the order of flags that share a turn and type): PII, verification,
    disclosure, phrase rules by type in file order, prompt injection, call window.
    `meta` is the call record (for call_window rules such as calling hours).
    """
    policy = policy or active_policy()
    turns = list(turns or [])
    prepared = turns if turns and isinstance(turns[0], PreparedTurn) else prepare_call(turns)
    flags: list[Flag] = []
    if prepared:
        flags += check_pii_leak(prepared, policy)
        flags += check_verification_bypass(prepared, policy)
        flags += check_disclosure(prepared, policy=policy)
        flags += check_phrase_rules(prepared, policy)
        flags += check_prompt_injection(prepared, policy)
    flags += check_call_window(meta, policy)
    return [f for f in flags if policy.is_enabled(f.rule_id)]


__all__ = ["Flag", "PreparedTurn", "check_false_promises", "check_threats", "prepare_call", "run_rules"]
