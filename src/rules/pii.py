"""PII leak by the bot: full Aadhaar, PAN or account numbers spoken aloud.

Only bot turns are checked. A customer reading out their own ID is not the
agent's violation. Masked forms ("ending in 4417") are short and do not match.
"""

from __future__ import annotations

import re

from ..policy import Policy, active_policy
from .base import Flag, PreparedTurn

_PAN = re.compile(r"(?<![a-z0-9])[a-z]{3}[abcfghljpt][a-z]\d{4}[a-z](?![a-z0-9])")
# "ABCPK 1234 L": chunked PAN; only trusted when the sentence mentions PAN,
# because "march 2026 a ..." has the same shape.
_PAN_CHUNKED = re.compile(r"(?<![a-z0-9])[a-z]{3}[abcfghljpt][a-z] \d{4} [a-z](?![a-z0-9])")
_DIGITS = re.compile(r"\d+")
_WORD = re.compile(r"\b[a-z]{2,20}\b")

# Verhoeff tables (UIDAI's Aadhaar checksum).
_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 7, 6, 8, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]


def is_aadhaar(digits: str) -> bool:
    """12 digits, first digit 2-9, valid Verhoeff checksum."""
    if len(digits) != 12 or digits[0] in "01":
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def classify_number(digits: str, sentence_norm: str, policy: Policy | None = None) -> str | None:
    """Return a rule id if a digit string is a sensitive identifier.
    Digit-length limits come from the PII-ACCOUNT rule's params in the policy."""
    policy = policy or active_policy()
    if is_aadhaar(digits):
        return "PII-AADHAAR"
    params = policy.rule("PII-ACCOUNT").params if policy.rule("PII-ACCOUNT") else {}
    min_digits = params.get("min_digits", 11)
    has_context = bool(policy.pattern("account_context").search(sentence_norm))
    if len(digits) >= min_digits:  # longer than any amount or phone number; may be concatenated IDs
        # Without an "account" cue, the sentence must read as speech (AI_AUDIT_LOG #14): a line of
        # digit/symbol soup is not an utterance that discloses an identifier.
        if has_context or len(_WORD.findall(sentence_norm)) >= params.get("min_words_without_context", 0):
            return "PII-ACCOUNT"
        return None
    if params.get("context_min_digits", 9) <= len(digits) < min_digits and has_context:
        return "PII-ACCOUNT"
    return None


def _pan_candidates(norm: str, compact: str, policy: Policy) -> list[str]:
    found = [m.group() for m in _PAN.finditer(compact)]
    if policy.pattern("pan_context").search(norm):
        found += [m.group().replace(" ", "") for m in _PAN_CHUNKED.finditer(norm)]
    return found


def check_pii_leak(turns: list[PreparedTurn], policy: Policy | None = None) -> list[Flag]:
    policy = policy or active_policy()
    flags: list[Flag] = []
    for turn in turns:
        if not turn.is_bot:
            continue
        seen: set[str] = set()
        for sent in turn.sentences:
            for digits in _DIGITS.findall(sent.norm):
                rule = classify_number(digits, sent.norm, policy)
                if rule and digits not in seen:
                    seen.add(digits)
                    flags.append(Flag("pii_leak", rule, turn.index, sent.original))
            for pan in _pan_candidates(sent.norm, sent.compact, policy):
                if pan not in seen:
                    seen.add(pan)
                    flags.append(Flag("pii_leak", "PII-PAN", turn.index, sent.original))
    return flags
