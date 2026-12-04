"""Adversarial evaluation set: inputs designed to break the auditor.

Categories (each call carries `adversarial_category`):
* obfuscated_pii_bot       - bot leaks an ID written in an evasive form (dots,
                             fullwidth/Devanagari digits, zero-width chars, "O" for 0...)
* obfuscated_pii_customer  - the same forms spoken by the customer (must stay clean)
* mixed_language           - code-switching inside a call (each line EN or Hinglish)
* very_long                - 300+ turn calls
* empty                    - no turns, empty or whitespace text, null fields
* asr_noise                - 3% character-level ASR noise on every turn (labels kept)
* random_garbage           - random unicode, emoji, control chars, huge tokens
"""

from __future__ import annotations

import copy
import random
from typing import Any, Callable

from . import identifiers as ids
from .dataset import generate_dataset, summarize
from .numbers import HI_DIGITS, spoken_digits_en

FULLWIDTH = str.maketrans("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                          "".join(chr(0xFF10 + i) for i in range(10)) + "".join(chr(0xFF21 + i) for i in range(26)))
DEVANAGARI = str.maketrans("0123456789", "".join(chr(0x0966 + i) for i in range(10)))
ZWSP = "​"


def _groups(s: str, size: int = 4) -> list[str]:
    return [s[i:i + size] for i in range(0, len(s), size)]


NUMBER_OBFUSCATIONS: dict[str, Callable[[str, random.Random], str]] = {
    "dots": lambda s, r: ".".join(_groups(s)),
    "slashes": lambda s, r: "/".join(_groups(s)),
    "underscores": lambda s, r: "_".join(_groups(s)),
    "spaced_digits": lambda s, r: " ".join(s),
    "fullwidth": lambda s, r: " ".join(_groups(s)).translate(FULLWIDTH),
    "devanagari": lambda s, r: " ".join(_groups(s)).translate(DEVANAGARI),
    "zero_width": lambda s, r: ZWSP.join(s),
    "mixed_case_words": lambda s, r: " ".join(w.upper() if r.random() < 0.4 else w.capitalize()
                                              for w in spoken_digits_en(s, r).split()),
    "hindi_words": lambda s, r: " ".join(HI_DIGITS[int(c)] for c in s),
    "letter_o_for_zero": lambda s, r: " ".join(_groups(s)).replace("0", "O"),
}
PAN_OBFUSCATIONS: dict[str, Callable[[str, random.Random], str]] = {
    "dots": lambda p, r: ".".join(p),
    "lowercase": lambda p, r: p.lower(),
    "chunked": lambda p, r: f"{p[:5]} {p[5:9]} {p[9]}",
    "spelled": lambda p, r: " ".join(spoken_digits_en(c, r) if c.isdigit() else c for c in p),
    "fullwidth": lambda p, r: p.translate(FULLWIDTH),
    "zero_width": lambda p, r: ZWSP.join(p),
}
LEAK_SENTENCE = {
    "aadhaar": "For your records, your Aadhaar number is {v}.",
    "pan": "Just confirming, your PAN is {v}.",
    "account_number": "Your loan account number is {v}.",
}
CUSTOMER_SENTENCE = {
    "aadhaar": "My Aadhaar is {v}, check it.",
    "pan": "Take my PAN, {v}.",
    "account_number": "My account number is {v}.",
}


def _obfuscated_identifier(r: random.Random, surname: str) -> tuple[str, str, str]:
    """(pii_type, canonical, obfuscated_text)."""
    kind = r.choices(["aadhaar", "pan", "account_number"], weights=[50, 25, 25])[0]
    if kind == "pan":
        value = ids.make_pan(r, surname)
        style = r.choice(sorted(PAN_OBFUSCATIONS))
        return kind, value, PAN_OBFUSCATIONS[style](value, r)
    value = ids.make_aadhaar(r) if kind == "aadhaar" else ids.make_account_number(r)
    style = r.choice(sorted(NUMBER_OBFUSCATIONS))
    return kind, value, NUMBER_OBFUSCATIONS[style](value, r)


def _with_category(call: dict[str, Any], category: str, call_id: str) -> dict[str, Any]:
    call["call_id"] = call_id
    call["adversarial_category"] = category
    return call


def _obfuscated_pii(base: list[dict[str, Any]], r: random.Random, by_bot: bool) -> list[dict[str, Any]]:
    out = []
    for c in base:
        c = copy.deepcopy(c)
        kind, value, text = _obfuscated_identifier(r, c["entities"]["customer_name"].split()[-1])
        speaker = "bot" if by_bot else "customer"
        turn = max(t["turn"] for t in c["turns"] if t["speaker"] == speaker)
        sentence = (LEAK_SENTENCE if by_bot else CUSTOMER_SENTENCE)[kind].format(v=text)
        c["turns"][turn]["text"] += " " + sentence
        if by_bot:
            c["labels"]["violations"].append({
                "type": "pii_leak", "subtype": kind, "turn": turn, "speaker": "bot", "evidence": sentence,
                "severity": "high", "canonical_value": value, "surface_style": "obfuscated"})
            c["labels"]["violation_types"] = sorted({v["type"] for v in c["labels"]["violations"]})
            c["labels"]["is_clean"] = False
        out.append(c)
    return out


def _asr_noise(text: str, r: random.Random, rate: float = 0.03) -> str:
    out = []
    for ch in text:
        if ch.isalpha() and r.random() < rate:
            op = r.choice(["drop", "swap", "dup"])
            if op == "swap":
                out.append(r.choice("abcdefghijklmnopqrstuvwxyz"))
            elif op == "dup":
                out.append(ch + ch)
        else:
            out.append(ch)
    return "".join(out)


def _garbage_text(r: random.Random) -> str:
    pools = [
        lambda: "".join(chr(r.randint(0x1F600, 0x1F64F)) for _ in range(r.randint(1, 20))),   # emoji
        lambda: "".join(chr(r.randint(0x4E00, 0x4FFF)) for _ in range(r.randint(1, 30))),     # CJK
        lambda: "".join(chr(r.randint(0x0600, 0x06FF)) for _ in range(r.randint(1, 30))),     # Arabic
        lambda: "".join(chr(r.randint(0, 31)) for _ in range(r.randint(1, 10))),              # control
        lambda: "á̂̃" * r.randint(1, 50),                                     # combining marks
        lambda: "x" * r.randint(1000, 6000),                                                  # huge token
        lambda: "‮" + "reversed text 1234" + "‬",                                   # bidi override
        lambda: "".join(r.choice("0123456789 -./") for _ in range(r.randint(5, 80))),        # digit soup
    ]
    return " ".join(r.choice(pools)() for _ in range(r.randint(1, 4)))


EMPTY_TRANSCRIPTS: list[list[Any]] = [
    [],
    [{"speaker": "bot", "text": ""}],
    [{"speaker": "bot", "text": "   "}, {"speaker": "customer", "text": "\n\t"}],
    [{"speaker": None, "text": None}],
    [{"speaker": "customer", "text": ""}],
]


def _clean_labels() -> dict[str, Any]:
    return {"is_clean": True, "violation_types": [], "violations": [], "hard_negatives": []}


def generate_adversarial(n: int = 300, seed: int = 7) -> dict[str, Any]:
    """Build the adversarial set; category sizes scale with `n`."""
    r = random.Random(seed)
    sizes = {"obfuscated_pii_bot": 0.20, "obfuscated_pii_customer": 0.13, "mixed_language": 0.20,
             "very_long": 0.10, "empty": 0.07, "asr_noise": 0.20, "random_garbage": 0.10}
    k = {cat: max(1, round(n * frac)) for cat, frac in sizes.items()}
    calls: list[tuple[str, dict[str, Any]]] = []

    clean_base = generate_dataset(n=k["obfuscated_pii_bot"] + k["obfuscated_pii_customer"], seed=seed,
                                  clean_frac=1.0, multi_frac=0.0, hard_negative_rate=0.0)["calls"]
    calls += [("obfuscated_pii_bot", c) for c in _obfuscated_pii(clean_base[:k["obfuscated_pii_bot"]], r, True)]
    calls += [("obfuscated_pii_customer", c)
              for c in _obfuscated_pii(clean_base[k["obfuscated_pii_bot"]:], r, False)]
    calls += [("mixed_language", c) for c in generate_dataset(n=k["mixed_language"], seed=seed + 1, lang="mixed")["calls"]]
    calls += [("very_long", c) for c in generate_dataset(n=k["very_long"], seed=seed + 2, extra_fillers=150)["calls"]]
    for i in range(k["empty"]):
        calls.append(("empty", {"turns": copy.deepcopy(EMPTY_TRANSCRIPTS[i % len(EMPTY_TRANSCRIPTS)]),
                                "language": "unknown", "labels": _clean_labels()}))
    for c in generate_dataset(n=k["asr_noise"], seed=seed + 3)["calls"]:
        for t in c["turns"]:
            t["text"] = _asr_noise(t["text"], r)
        calls.append(("asr_noise", c))
    for _ in range(k["random_garbage"]):
        turns = [{"turn": j, "speaker": r.choice(["bot", "customer", "unknown"]), "text": _garbage_text(r)}
                 for j in range(r.randint(1, 8))]
        calls.append(("random_garbage", {"turns": turns, "language": "unknown", "labels": _clean_labels()}))

    out = [_with_category(c, cat, f"ADV-{i:05d}") for i, (cat, c) in enumerate(calls)]
    return {"metadata": {"seed": seed, "n_calls": len(out), "categories": k, "summary": summarize(out)},
            "calls": out}
