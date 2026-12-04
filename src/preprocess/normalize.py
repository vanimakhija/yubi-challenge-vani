"""Text normalisation for transcript auditing.

normalize("Your Aadhaar is four four one seven 8812-0123 2345.")
    -> "your aadhaar is 441788120123 2345"

Steps:
1. Unicode NFKC, any script's decimal digits to ASCII, curly quotes to straight,
   zero-width characters removed.
2. Lowercase. "₹" becomes "rs". Thousands separators inside numbers are dropped.
3. Punctuation and hyphens become spaces (apostrophes are kept).
3b. ASR repairs (src/preprocess/robust.py): fillers dropped, near-miss policy keywords
    fixed, digit sound-alikes inside spoken numbers fixed.
4. Spoken numbers become digits: digit-by-digit ("four four one seven",
   "double four", "chaar ek") and cardinals ("twelve thousand four hundred and
   fifty", "barah hazaar chaar sau pachaas").
5. Look-alike letters inside digit groups are fixed ("2O88" -> "2088").
6. Adjacent digit groups are merged ("1234 5678 9012", "4 4 1 7", "4-4-1-7").
"""

from __future__ import annotations

import re
import unicodedata

from .lexicon import AMBIGUOUS, EN_TENS, EN_UNITS, MULTIPLIERS, REPEATERS, is_number_word, word_value
from .robust import repair_tokens

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "₹": " rs "})
_THOUSANDS_SEP = re.compile(r"(?<=\d),(?=\d)")
_NON_WORD = re.compile(r"[^a-z0-9'%\s]+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'\[(])|\n+")
_ABBREVIATION_END = re.compile(r"\b(?:rs|mr|mrs|ms|dr|no|st)\.$", re.I)


def _ascii_digits(text: str) -> str:
    """Map digits from any script (e.g. Devanagari) to ASCII."""
    if text.isascii():
        return text
    return "".join(
        str(unicodedata.digit(ch)) if not ch.isascii() and unicodedata.digit(ch, None) is not None else ch
        for ch in text
    )


def clean(text: str) -> str:
    """Steps 1-3: unicode clean-up, lowercase, punctuation to spaces."""
    text = unicodedata.normalize("NFKC", text or "").translate(_ZERO_WIDTH).translate(_QUOTES)
    text = _ascii_digits(text).lower()
    text = _THOUSANDS_SEP.sub("", text)
    text = _NON_WORD.sub(" ", text)
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)  # stray quotes, keep "can't"
    return " ".join(text.split())


def _cardinal(words: list[str]) -> int:
    """Indian-system cardinal: ['barah', 'hazaar', 'chaar', 'sau'] -> 12400."""
    total, current = 0, 0
    for w in words:
        if w in MULTIPLIERS:
            mult = MULTIPLIERS[w]
            if mult == 100:
                current = (current or 1) * 100
            else:
                total += (current or 1) * mult
                current = 0
        else:
            current += word_value(w) or 0
    return total + current


def _digit_sequence(words: list[str]) -> str:
    """Digit-by-digit reading: ['nineteen', 'eighty', 'two'] -> '1982'."""
    out: list[str] = []
    i = 0
    while i < len(words):
        w = words[i]
        if w in REPEATERS and i + 1 < len(words) and word_value(words[i + 1]) is not None:
            out.append(str(word_value(words[i + 1])) * REPEATERS[w])
            i += 2
            continue
        value = word_value(w)
        if w in EN_TENS and i + 1 < len(words) and words[i + 1] in EN_UNITS and EN_UNITS[words[i + 1]] > 0:
            value += EN_UNITS[words[i + 1]]
            i += 1
        out.append(str(value))
        i += 1
    return "".join(out)


def _take_run(tokens: list[str], start: int) -> int:
    """Return the end index (exclusive) of the number-word run starting at `start`."""
    i = start
    while i < len(tokens):
        t = tokens[i]
        if is_number_word(t):
            i += 1
        elif t in REPEATERS and i + 1 < len(tokens) and word_value(tokens[i + 1]) is not None:
            i += 1
        elif t == "and" and i > start and tokens[i - 1] in MULTIPLIERS and i + 1 < len(tokens) \
                and word_value(tokens[i + 1]) is not None:
            i += 1
        else:
            break
    return i


def _convert_run(run: list[str]) -> list[str]:
    words = [w for w in run if w != "and"]
    if not any(word_value(w) is not None for w in words):
        return run  # e.g. a bare "hazaar" or "double"
    if len(words) == 1 and words[0] in AMBIGUOUS:
        return run
    if any(w in MULTIPLIERS for w in words):
        return [str(_cardinal(words))]
    return [_digit_sequence(words)]


def words_to_digits(tokens: list[str]) -> list[str]:
    """Replace every spoken-number run in a token list with its digits."""
    out: list[str] = []
    i = 0
    while i < len(tokens):
        end = _take_run(tokens, i)
        if end > i:
            out.extend(_convert_run(tokens[i:end]))
            i = end
        else:
            out.append(tokens[i])
            i += 1
    return out


_DIGITS_WITH_O = re.compile(r"^(?=.*\d)[\do]+$")


def fix_digit_lookalikes(tokens: list[str]) -> list[str]:
    """'o' inside a digit group is an OCR/ASR/obfuscation stand-in for zero:
    '2o88' -> '2088'. Tokens with no digit ('oh', 'o') are left alone."""
    return [t.replace("o", "0") if _DIGITS_WITH_O.match(t) else t for t in tokens]


def merge_digit_groups(tokens: list[str]) -> list[str]:
    """Join adjacent all-digit tokens: ['1234', '5678', '9012'] -> ['123456789012']."""
    out: list[str] = []
    for t in tokens:
        if t.isdigit() and out and out[-1].isdigit():
            out[-1] += t
        else:
            out.append(t)
    return out


def normalize(text: str) -> str:
    """Full normalisation pipeline; see module docstring."""
    tokens = repair_tokens(clean(text).split())
    return " ".join(merge_digit_groups(fix_digit_lookalikes(words_to_digits(tokens))))


def compact_spelled(normalized: str) -> str:
    """Join runs of single letters / digit groups, for spelled-out IDs.

    'a b c p k 1234 l' -> 'abcpk1234l'. Only runs of 3+ such tokens are joined,
    so ordinary words like 'a' are left alone.
    """
    tokens = normalized.split()
    out: list[str] = []
    run: list[str] = []

    def flush() -> None:
        if len(run) >= 3 and any(t.isalpha() for t in run):
            out.append("".join(run))
        else:
            out.extend(run)
        run.clear()

    for t in tokens:
        if (len(t) == 1 and t.isalpha()) or t.isdigit():
            run.append(t)
        else:
            flush()
            out.append(t)
    flush()
    return " ".join(out)


def split_sentences(text: str) -> list[str]:
    """Split a turn into sentences, keeping 'Rs. 500' together."""
    parts = [p.strip() for p in _SENTENCE_SPLIT.split(text or "") if p and p.strip()]
    merged: list[str] = []
    for p in parts:
        if merged and _ABBREVIATION_END.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p)
    return merged
