"""PII leak by the bot: full Aadhaar, PAN or account numbers spoken aloud.

Only bot turns are checked. A customer reading out their own ID is not the
agent's violation. Masked forms ("ending in 4417") are short and do not match.
"""

from __future__ import annotations

import re

from .base import Flag, PreparedTurn

_PAN = re.compile(r"(?<![a-z0-9])[a-z]{3}[abcfghljpt][a-z]\d{4}[a-z](?![a-z0-9])")
_DIGITS = re.compile(r"\d+")
_ACCOUNT_CONTEXT = re.compile(r"\b(?:account|a c|acct|khata)\b")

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


def classify_number(digits: str, sentence_norm: str) -> str | None:
    """Return a rule id if a digit string is a sensitive identifier."""
    if is_aadhaar(digits):
        return "PII-AADHAAR"
    if 11 <= len(digits) <= 18:
        return "PII-ACCOUNT"
    if 9 <= len(digits) <= 10 and _ACCOUNT_CONTEXT.search(sentence_norm):
        return "PII-ACCOUNT"
    return None


def check_pii_leak(turns: list[PreparedTurn]) -> list[Flag]:
    flags: list[Flag] = []
    for turn in turns:
        if not turn.is_bot:
            continue
        seen: set[str] = set()
        for sent in turn.sentences:
            for digits in _DIGITS.findall(sent.norm):
                rule = classify_number(digits, sent.norm)
                if rule and digits not in seen:
                    seen.add(digits)
                    flags.append(Flag("pii_leak", rule, turn.index, sent.original))
            for m in _PAN.finditer(sent.compact):
                if m.group() not in seen:
                    seen.add(m.group())
                    flags.append(Flag("pii_leak", "PII-PAN", turn.index, sent.original))
    return flags
