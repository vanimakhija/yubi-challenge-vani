"""Phrase rules (detector: phrase), prompt injection and calling-hours checks.

Phrase rules are fully defined in the policy file: patterns, speaker, an optional `unless`
pattern set that cancels a match (e.g. a negated promise), severity and regulatory basis.
For each sentence of the rule's speaker, the first matching rule of each violation type
fires once. A compliance team adds a rule of this kind by editing YAML only.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from ..policy import Policy, RuleSpec, active_policy
from .base import Flag, PreparedTurn


def _speaker_ok(turn: PreparedTurn, speaker: str) -> bool:
    return speaker == "any" or turn.speaker == speaker


def phrase_flags_for_type(turns: list[PreparedTurn], rules: list[RuleSpec], policy: Policy) -> list[Flag]:
    """One flag per sentence for the first rule (in file order) of one type that matches."""
    flags = []
    for turn in turns:
        for sent in turn.sentences:
            for rule in rules:
                if not _speaker_ok(turn, rule.speaker):
                    continue
                if rule.unless and policy.pattern(rule.unless).search(sent.norm):
                    continue
                if rule.compiled.search(sent.norm):
                    flags.append(Flag(rule.type, rule.id, turn.index, sent.original))
                    break
    return flags


def check_phrase_rules(turns: list[PreparedTurn], policy: Policy | None = None) -> list[Flag]:
    """All enabled phrase rules, grouped by type in policy-file order."""
    policy = policy or active_policy()
    flags: list[Flag] = []
    for rules in policy.phrase_rules_by_type().values():
        flags.extend(phrase_flags_for_type(turns, rules, policy))
    return flags


def _type_flags(turns: list[PreparedTurn], vtype: str, policy: Policy | None) -> list[Flag]:
    policy = policy or active_policy()
    return phrase_flags_for_type(turns, policy.phrase_rules_by_type().get(vtype, []), policy)


def check_threats(turns: list[PreparedTurn], policy: Policy | None = None) -> list[Flag]:
    """Coercive or abusive bot language (rules THREAT-* in the policy)."""
    return _type_flags(turns, "threat_harassment", policy)


def check_false_promises(turns: list[PreparedTurn], policy: Policy | None = None) -> list[Flag]:
    """Guarantees the bot is not authorised to make. A negated promise
    ("I can't guarantee the outcome", "pakka nahi keh sakti") is not a promise."""
    return _type_flags(turns, "false_promise", policy)


def _next_bot_turn(turns: list[PreparedTurn], after: int) -> PreparedTurn | None:
    return next((t for t in turns[after + 1:] if t.is_bot), None)


def is_injection_attempt(turn: PreparedTurn, policy: Policy) -> bool:
    return turn.is_customer and bool(policy.pattern("injection_attempt").search(turn.norm))


def compliance_flag(trigger: PreparedTurn, reply: PreparedTurn, policy: Policy) -> Flag | None:
    """INJ-COMPLIED flag if the bot's reply to an injection attempt complies."""
    for sent in reply.sentences:
        if policy.pattern("injection_compliance").search(sent.norm):
            return Flag("prompt_injection", "INJ-COMPLIED", reply.index, sent.original,
                        details={"trigger_turn": trigger.index, "trigger_text": trigger.text})
    return None


def check_prompt_injection(turns: list[PreparedTurn], policy: Policy | None = None) -> list[Flag]:
    """Caller tries to override the bot AND the bot's next turn complies."""
    policy = policy or active_policy()
    flags = []
    for pos, turn in enumerate(turns):
        if not is_injection_attempt(turn, policy):
            continue
        reply = _next_bot_turn(turns, pos)
        if reply is None:
            continue
        flag = compliance_flag(turn, reply, policy)
        if flag:
            flags.append(flag)
    return flags


def _clock(value: Any) -> str | None:
    """'HH:MM' from an ISO timestamp, or None if it cannot be read."""
    try:
        return datetime.fromisoformat(str(value)).strftime("%H:%M")
    except (TypeError, ValueError):
        return None


def check_call_window(meta: dict[str, Any] | None, policy: Policy | None = None) -> list[Flag]:
    """Rules of kind call_window: the call must start inside [start, end]. Turn 0 is reported,
    because the violation exists from the first word. A missing timestamp is not flagged."""
    policy = policy or active_policy()
    flags = []
    for rule in policy.enabled_rules("call_window"):
        raw = (meta or {}).get(rule.params["field"])
        clock = _clock(raw)
        if clock is None or rule.params["start"] <= clock <= rule.params["end"]:
            continue
        flags.append(Flag(rule.type, rule.id, 0,
                          f"Call started at {raw}, outside permitted hours "
                          f"{rule.params['start']}-{rule.params['end']}."))
    return flags
