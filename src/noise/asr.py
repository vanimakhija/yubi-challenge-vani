"""Simulated speech-to-text errors, at a controllable word error rate (WER).

Real calls reach the auditor through ASR, which makes characteristic mistakes. For each word,
with probability `wer`, one error is applied:

* deletion        - the word is dropped                          ("is being recorded" -> "is recorded")
* substitution    - a homophone or common confusion              ("your" -> "you're", "loan" -> "lone")
                    or, failing that, a misspelling: dropped, doubled, swapped or
                    replaced letter                              ("recorded" -> "recrded")
* digit error     - numbers are the words ASR gets wrong most:
                    a digit word becomes a sound-alike           ("four" -> "for", "eight" -> "ate")
                    or a digit is replaced or dropped            ("4417" -> "4817" / "417")
* insertion       - a filler word is inserted after the word     ("umm", "uh", "haan", "matlab")

On top of that, ASR output often has no punctuation or casing: each turn loses its punctuation
and capitals with probability min(1, 4 * wer).

Everything is driven by a seeded random.Random, so a (call, wer, seed) triple always produces the
same transcript. Labels are kept unchanged: they describe what the bot actually said, so a
violation the noise destroys counts as a miss. The measured WER, (S + D + I) / N, is recorded
on each corrupted call.
"""

from __future__ import annotations

import copy
import random
import re
from typing import Any

HOMOPHONES: dict[str, list[str]] = {
    "your": ["you're", "you"], "you're": ["your"], "their": ["there"], "there": ["their"],
    "to": ["two", "too"], "too": ["to"], "for": ["four"], "no": ["know"], "know": ["no"],
    "right": ["write"], "here": ["hear"], "hear": ["here"], "by": ["buy", "bye"], "due": ["dew", "do"],
    "loan": ["lone", "lawn"], "pay": ["pe", "pey"], "paid": ["payed"], "would": ["wood"],
    "account": ["a count"], "amount": ["a mount"], "call": ["cal", "col"], "is": ["his"],
    "we": ["wee"], "will": ["well"], "can": ["kan"], "the": ["a", "da"], "and": ["an", "end"],
    "hai": ["he", "hain"], "nahi": ["nai", "nahin"], "aap": ["ap", "aapko"], "hoon": ["hun"],
    "kya": ["kia"], "aapka": ["apka"], "baat": ["bat"], "abhi": ["abi"], "main": ["mein"],
    "rupees": ["rupee", "ruppes"], "emi": ["emmy", "ami"], "cibil": ["sibil", "civil"],
}
DIGIT_SOUNDALIKES: dict[str, list[str]] = {
    "zero": ["hero", "zeros"], "one": ["won", "on"], "two": ["to", "too"], "three": ["tree", "free"],
    "four": ["for", "fore"], "five": ["fife", "hive"], "six": ["sicks", "sex"], "seven": ["severn"],
    "eight": ["ate", "it"], "nine": ["nein", "mine"],
    "ek": ["eck"], "do": ["doh"], "teen": ["tin"], "chaar": ["char"], "paanch": ["panch"],
    "chhah": ["che"], "saat": ["sat"], "aath": ["aat"], "nau": ["now"], "shunya": ["sunya"],
}
FILLERS = ["umm", "uh", "uhh", "hmm", "haan", "matlab", "like", "you know", "na"]
LETTER_SWAPS = {"a": "e", "e": "a", "i": "e", "o": "u", "u": "o", "s": "z", "c": "k", "k": "c",
                "v": "w", "w": "v", "d": "t", "t": "d", "b": "p", "p": "b", "n": "m", "m": "n"}
_PUNCT = re.compile(r"[.,!?;:\"]+")
_TOKEN = re.compile(r"\S+")
_EDGE = re.compile(r"^([^\w]*)(.*?)([^\w]*)$", re.S)


def _misspell(word: str, rng: random.Random) -> str:
    if len(word) < 3:
        return word + word[-1]
    i = rng.randrange(1, len(word) - 1)
    op = rng.random()
    if op < 0.3:
        return word[:i] + word[i + 1:]                            # dropped letter
    if op < 0.5:
        return word[:i] + word[i] + word[i:]                      # doubled letter
    if op < 0.7 and i + 1 < len(word):
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]    # swapped letters
    ch = word[i].lower()
    return word[:i] + LETTER_SWAPS.get(ch, ch) + word[i + 1:]     # sound-alike letter


def _digit_error(core: str, rng: random.Random) -> str:
    digits = [i for i, ch in enumerate(core) if ch.isdigit()]
    i = rng.choice(digits)
    if rng.random() < 0.5 and len(digits) > 1:
        return core[:i] + core[i + 1:]                            # dropped digit
    return core[:i] + str((int(core[i]) + rng.choice([1, 2, 3, 5, 7, 8, 9])) % 10) + core[i + 1:]


def _substitute(core: str, rng: random.Random) -> str:
    low = core.lower()
    if any(ch.isdigit() for ch in core):
        return _digit_error(core, rng)
    if low in DIGIT_SOUNDALIKES:
        return rng.choice(DIGIT_SOUNDALIKES[low])
    if low in HOMOPHONES:
        return rng.choice(HOMOPHONES[low])
    return _misspell(core, rng)


def corrupt_text(text: str, wer: float, rng: random.Random) -> tuple[str, dict[str, int]]:
    """Corrupt one turn. Returns (text, counts of words / substitutions / deletions / insertions)."""
    counts = {"words": 0, "sub": 0, "del": 0, "ins": 0}
    if not isinstance(text, str) or wer <= 0:
        counts["words"] = len(_TOKEN.findall(text)) if isinstance(text, str) else 0
        return text, counts
    out: list[str] = []
    for token in _TOKEN.findall(text):
        counts["words"] += 1
        lead, core, trail = _EDGE.match(token).groups()
        if not core or rng.random() >= wer:
            out.append(token)
            continue
        op = rng.random()
        if op < 0.25:
            counts["del"] += 1
            if trail:
                out.append(trail)
        elif op < 0.80:
            counts["sub"] += 1
            out.append(lead + _substitute(core, rng) + trail)
        else:
            counts["ins"] += 1
            out.append(token)
            out.append(rng.choice(FILLERS))
    noisy = " ".join(out)
    if rng.random() < min(1.0, 4 * wer):       # ASR output without punctuation or casing
        noisy = " ".join(_PUNCT.sub(" ", noisy).lower().split())
    return noisy, counts


def corrupt_call(call: dict[str, Any], wer: float, seed: int) -> dict[str, Any]:
    """A noisy copy of a call (labels untouched). Deterministic for (call_id, wer, seed)."""
    noisy = copy.deepcopy(call)
    rng = random.Random(f"{seed}:{wer}:{call.get('call_id')}")
    totals = {"words": 0, "sub": 0, "del": 0, "ins": 0}
    for turn in noisy.get("turns") or []:
        if isinstance(turn, dict):
            turn["text"], counts = corrupt_text(turn.get("text"), wer, rng)
            for k in totals:
                totals[k] += counts[k]
    noisy["asr_noise"] = {"target_wer": wer, "seed": seed, **totals,
                          "measured_wer": round((totals["sub"] + totals["del"] + totals["ins"])
                                                / max(1, totals["words"]), 4)}
    return noisy


def corrupt_calls(calls: list[dict[str, Any]], wer: float, seed: int) -> list[dict[str, Any]]:
    return [corrupt_call(c, wer, seed) for c in calls]


def measured_wer(calls: list[dict[str, Any]]) -> float:
    words = sum(c["asr_noise"]["words"] for c in calls)
    errors = sum(c["asr_noise"]["sub"] + c["asr_noise"]["del"] + c["asr_noise"]["ins"] for c in calls)
    return round(errors / max(1, words), 4)
