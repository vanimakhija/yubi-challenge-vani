"""Turn calls into ML instances.

* threat_harassment, false_promise: one instance per **bot sentence**. The label is
  positive when the sentence overlaps the labelled evidence span.
* prompt_injection: one instance per **(caller turn, next bot turn)** pair, since
  compliance is a property of the exchange, not of either side alone. The label
  is positive when the caller turn is a complied injection trigger.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..labels import gold_violations
from ..rules.base import PreparedTurn


@dataclass(frozen=True)
class Instance:
    text: str        # normalised model input
    turn: int        # turn to report as the location
    evidence: str    # original text to show a reviewer


def sentence_instances(turns: list[PreparedTurn]) -> list[Instance]:
    return [Instance(s.norm, t.index, s.original) for t in turns if t.is_bot for s in t.sentences if s.norm]


def exchange_instances(turns: list[PreparedTurn]) -> list[Instance]:
    out = []
    for pos, t in enumerate(turns):
        if not t.is_customer or not t.norm:
            continue
        reply = next((r for r in turns[pos + 1:] if r.is_bot), None)
        reply_norm = reply.norm if reply else ""
        out.append(Instance(f"caller {t.norm} botreply {reply_norm}", reply.index if reply else t.index,
                            f"Caller: {t.text} | Bot: {reply.text if reply else ''}"))
    return out


def instances_for(vtype: str, turns: list[PreparedTurn]) -> list[Instance]:
    return exchange_instances(turns) if vtype == "prompt_injection" else sentence_instances(turns)


def _overlaps(a: str, b: str) -> bool:
    return bool(a) and bool(b) and (a in b or b in a)


def instance_labels(vtype: str, call: dict[str, Any], turns: list[PreparedTurn]) -> list[int]:
    """Gold 0/1 label for each instance of `vtype` in a generated call."""
    gold = [v for v in gold_violations(call) if v["type"] == vtype]
    if vtype == "prompt_injection":
        triggers = {v["turn"] for v in gold}
        return [int(t.index in triggers) for t in turns if t.is_customer and t.norm]
    spans = {(v["turn"], v["evidence"]) for v in gold}
    return [int(any(turn == inst.turn and _overlaps(inst.evidence, ev) for turn, ev in spans))
            for inst in sentence_instances(turns)]
