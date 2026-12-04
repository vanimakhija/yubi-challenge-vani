"""ASR-robust token clean-up, applied inside normalize() before number parsing.

Three narrow repairs for errors speech-to-text makes, each driven by word lists in the policy
file (asr_robustness) so compliance can tune them:

1. Filler removal. Disfluencies ("umm", "uh", "hmm") are dropped. Meaningful short words such
   as "haan" (yes) are not fillers and are kept.
2. Fuzzy policy keywords. A token one edit away (insert, delete, substitute or swap two adjacent
   letters) from exactly one policy keyword is replaced by that keyword: "recrded" -> "recorded".
   Both the token and the keyword must have at least `fuzzy_min_length` letters, so short real
   words ("police"/"policy", "loan"/"lone") can never be confused. A token equally close to two
   keywords is left alone, and so is an inflection that differs only at the end ("configure").
3. Digit sound-alikes inside a spoken number. "four for one seven" -> "four four one seven".
   Only "for/fore", "ate", "won" and "tree" are repaired, and only when BOTH neighbours are digit
   words, so "EMI for twelve months" is untouched. "to"/"too" are never repaired: "one to two days"
   is common and correct.

Disable with AUDIT_ROBUST_NORMALIZATION=0 (or the robustness() context manager), which is how the
before/after comparison in reports/ is produced.
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
from functools import lru_cache
from typing import Iterator

from .lexicon import EN_UNITS, HI_NUMBERS

DIGIT_SOUNDALIKES = {"for": "four", "fore": "four", "ate": "eight", "won": "one", "tree": "three"}
_UNIT_WORDS = frozenset(EN_UNITS) | frozenset(w for w, v in HI_NUMBERS.items() if v < 10)

_override: ContextVar[bool | None] = ContextVar("robust_override", default=None)


@contextlib.contextmanager
def robustness(enabled: bool) -> Iterator[None]:
    """Temporarily force robust normalisation on or off (for before/after evaluation)."""
    token = _override.set(enabled)
    try:
        yield
    finally:
        _override.reset(token)


def robust_enabled() -> bool:
    forced = _override.get()
    if forced is not None:
        return forced
    from ..config import CONFIG  # late import: config -> policy -> (no preprocess)
    return CONFIG.robust_normalization


def within_one_edit(a: str, b: str) -> bool:
    """Optimal-string-alignment distance <= 1 (one insert, delete, substitute or adjacent swap)."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diff = [i for i in range(la) if a[i] != b[i]]
        if len(diff) == 1:
            return True
        return len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]]
    if la > lb:
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:]


class Repairer:
    def __init__(self, fillers: tuple[str, ...], keywords: tuple[str, ...], min_length: int) -> None:
        self.fillers = frozenset(fillers)
        self.min_length = min_length
        self.keywords = frozenset(k for k in keywords if len(k) >= min_length)
        self._by_deletion: dict[str, set[str]] = {}
        for k in self.keywords:
            for variant in {k} | {k[:i] + k[i + 1:] for i in range(len(k))}:
                self._by_deletion.setdefault(variant, set()).add(k)
        self.fix_word = lru_cache(maxsize=50_000)(self._fix_word)

    def _fix_word(self, token: str) -> str:
        if len(token) < self.min_length or token in self.keywords or not token.isalpha():
            return token
        candidates: set[str] = set()
        for variant in {token} | {token[:i] + token[i + 1:] for i in range(len(token))}:
            candidates |= self._by_deletion.get(variant, set())
        # A token that differs from a keyword only at the end is an inflection, not an ASR error
        # ("configure" / "configured", "relative" / "relatives"): leave it alone.
        close = [k for k in candidates if within_one_edit(token, k)
                 and not (k.startswith(token) or token.startswith(k))]
        return close[0] if len(close) == 1 else token

    def repair(self, tokens: list[str]) -> list[str]:
        tokens = [t for t in tokens if t not in self.fillers]
        out = [self.fix_word(t) for t in tokens]
        for i in range(1, len(out) - 1):
            if out[i] in DIGIT_SOUNDALIKES and out[i - 1] in _UNIT_WORDS and out[i + 1] in _UNIT_WORDS:
                out[i] = DIGIT_SOUNDALIKES[out[i]]
        return out


@lru_cache(maxsize=4)
def _repairer_for(policy_path: str) -> Repairer:
    from ..policy import load_policy
    asr = load_policy(policy_path).asr
    return Repairer(tuple(asr["filler_words"]), tuple(asr["fuzzy_keywords"]), int(asr["fuzzy_min_length"]))


def repairer() -> Repairer:
    from ..config import CONFIG
    return _repairer_for(str(CONFIG.policy_path))


def repair_tokens(tokens: list[str]) -> list[str]:
    return repairer().repair(tokens) if robust_enabled() else tokens
