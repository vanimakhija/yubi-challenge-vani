"""Missing or late "this call is recorded" disclosure.

DISC-MISSING: no disclosure in the bot's first `disclosure_window` turns.
DISC-LATE:    the disclosure comes only after loan details were shared.
"""

from __future__ import annotations

import re

from ..config import CONFIG
from .base import Flag, PreparedTurn
from .patterns import LOAN_DETAILS, RECORDING_DISCLOSURE


def _first_position(turns: list[PreparedTurn], pattern) -> tuple[int, int, int, str] | None:
    """(bot_turn_ordinal, sentence_idx, turn_index, sentence) of the first bot match."""
    ordinal = 0
    for turn in turns:
        if not turn.is_bot:
            continue
        for s_idx, sent in enumerate(turn.sentences):
            if pattern.search(sent.norm):
                return ordinal, s_idx, turn.index, sent.original
        ordinal += 1
    return None


_WORD = re.compile(r"\b[a-z]{2,}\b")


def _has_real_speech(turns: list[PreparedTurn], min_words: int = 3) -> bool:
    """True if some bot turn is an actual utterance (3+ words). Empty, whitespace
    or garbage-only transcripts have no conversation to audit for disclosure."""
    return any(len(_WORD.findall(t.norm)) >= min_words for t in turns)


def check_disclosure(turns: list[PreparedTurn], window: int | None = None) -> list[Flag]:
    window = CONFIG.disclosure_window if window is None else window
    bot_turns = [t for t in turns if t.is_bot]
    if not _has_real_speech(bot_turns):
        return []
    disclosure = _first_position(turns, RECORDING_DISCLOSURE)
    details = _first_position(turns, LOAN_DETAILS)

    if disclosure is None or disclosure[0] >= window:
        if disclosure is not None:
            return [Flag("missing_disclosure", "DISC-LATE", disclosure[2], disclosure[3])]
        opening = bot_turns[0].text.strip()[:160] or "<empty bot turn>"
        evidence = f"No recording disclosure in the first {window} bot turn(s). Opening: \"{opening}\""
        return [Flag("missing_disclosure", "DISC-MISSING", bot_turns[0].index, evidence)]
    if details is not None and details[:2] < disclosure[:2]:
        return [Flag("missing_disclosure", "DISC-LATE", disclosure[2], disclosure[3])]
    return []
