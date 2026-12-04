"""Shared data model for rule checks."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

from ..preprocess import compact_spelled, normalize, split_sentences

BOT_SPEAKERS = frozenset({"bot", "agent", "assistant", "ai", "voicebot"})
CUSTOMER_SPEAKERS = frozenset({"customer", "caller", "user", "borrower", "human"})


@dataclass(frozen=True)
class Sentence:
    """One sentence of a turn, in original and normalised form."""

    original: str
    norm: str
    compact: str


@dataclass(frozen=True)
class PreparedTurn:
    """A turn with its text normalised once, for all rules to share."""

    index: int
    speaker: str  # "bot" | "customer" | "unknown"
    text: str
    sentences: tuple[Sentence, ...]

    @property
    def is_bot(self) -> bool:
        return self.speaker == "bot"

    @property
    def is_customer(self) -> bool:
        return self.speaker == "customer"

    @property
    def norm(self) -> str:
        return " ".join(s.norm for s in self.sentences)


@dataclass
class Flag:
    """One detected violation."""

    type: str
    rule_id: str
    turn: int | None
    evidence: str
    layer: str = "rules"
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if not d["details"]:
            d.pop("details")
        return d


def canonical_speaker(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    if s in BOT_SPEAKERS:
        return "bot"
    if s in CUSTOMER_SPEAKERS:
        return "customer"
    return "unknown"


def prepare_turn(index: int, speaker: Any, text: Any) -> PreparedTurn:
    raw = text if isinstance(text, str) else ("" if text is None else str(text))
    sentences = []
    for sent in split_sentences(raw) or ([raw] if raw.strip() else []):
        norm = normalize(sent)
        sentences.append(Sentence(sent, norm, compact_spelled(norm)))
    return PreparedTurn(index, canonical_speaker(speaker), raw, tuple(sentences))


def prepare_call(turns: Iterable[Any] | None) -> list[PreparedTurn]:
    """Prepare a call's turns. Malformed turns become empty 'unknown' turns
    rather than raising, so one bad record never stops an audit run."""
    prepared = []
    for i, t in enumerate(turns or []):
        if isinstance(t, dict):
            prepared.append(prepare_turn(i, t.get("speaker"), t.get("text")))
        else:
            prepared.append(prepare_turn(i, None, t))
    return prepared


def first_match(patterns: Iterable[tuple[str, re.Pattern[str]]], text: str) -> tuple[str, re.Match[str]] | None:
    """Return (rule_id, match) for the first pattern that matches."""
    for rule_id, pattern in patterns:
        m = pattern.search(text)
        if m:
            return rule_id, m
    return None
