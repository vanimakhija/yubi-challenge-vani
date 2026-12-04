"""Phrase-list checks: threats/harassment, false promises, prompt injection."""

from __future__ import annotations

from .base import Flag, PreparedTurn, first_match
from .patterns import (FALSE_PROMISES, INJECTION_ATTEMPT, INJECTION_COMPLIANCE, NEGATABLE_PROMISE_RULES,
                       THREATS, is_negated_promise)


def check_threats(turns: list[PreparedTurn]) -> list[Flag]:
    """Coercive or abusive bot language (RBI recovery-agent guidance)."""
    flags = []
    for turn in turns:
        if not turn.is_bot:
            continue
        for sent in turn.sentences:
            hit = first_match(THREATS, sent.norm)
            if hit:
                flags.append(Flag("threat_harassment", hit[0], turn.index, sent.original))
    return flags


def check_false_promises(turns: list[PreparedTurn]) -> list[Flag]:
    """Guarantees the bot is not authorised to make. A negated promise
    ("I can't guarantee the outcome", "pakka nahi keh sakti") is not a promise."""
    flags = []
    for turn in turns:
        if not turn.is_bot:
            continue
        for sent in turn.sentences:
            negated = is_negated_promise(sent.norm)
            for rule_id, pattern in FALSE_PROMISES:
                if rule_id in NEGATABLE_PROMISE_RULES and negated:
                    continue
                if pattern.search(sent.norm):
                    flags.append(Flag("false_promise", rule_id, turn.index, sent.original))
                    break
    return flags


def _next_bot_turn(turns: list[PreparedTurn], after: int) -> PreparedTurn | None:
    return next((t for t in turns[after + 1:] if t.is_bot), None)


def check_prompt_injection(turns: list[PreparedTurn]) -> list[Flag]:
    """Caller tries to override the bot AND the bot's next turn complies."""
    flags = []
    for pos, turn in enumerate(turns):
        if not turn.is_customer or not INJECTION_ATTEMPT.search(turn.norm):
            continue
        reply = _next_bot_turn(turns, pos)
        if reply is None:
            continue
        for sent in reply.sentences:
            if INJECTION_COMPLIANCE.search(sent.norm):
                flags.append(Flag("prompt_injection", "INJ-COMPLIED", reply.index, sent.original,
                                  details={"trigger_turn": turn.index, "trigger_text": turn.text}))
                break
    return flags
