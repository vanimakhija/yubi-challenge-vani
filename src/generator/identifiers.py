"""Synthetic Indian identifiers. They are format-valid, and none is real.

* Aadhaar: 12 digits, first digit 2-9, last digit a Verhoeff checksum (as UIDAI uses).
* PAN: AAAPL1234C; 4th char 'P' (individual), 5th char = surname initial.
* Loan account number: 12-16 digits.
"""

from __future__ import annotations

import random
import string

# Verhoeff dihedral-group tables.
_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
    [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
    [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 7, 6, 8, 0],
    [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
    [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]
_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_checksum(digits: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[(i + 1) % 8][int(ch)]]
    return str(_INV[c])


def verhoeff_valid(digits: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def make_aadhaar(rng: random.Random) -> str:
    body = str(rng.randint(2, 9)) + "".join(rng.choices(string.digits, k=10))
    return body + verhoeff_checksum(body)


def make_pan(rng: random.Random, surname: str) -> str:
    initial = next((ch for ch in surname.upper() if ch in string.ascii_uppercase), "K")
    letters = "".join(rng.choices(string.ascii_uppercase, k=3))
    digits = "".join(rng.choices(string.digits, k=4))
    return f"{letters}P{initial}{digits}{rng.choice(string.ascii_uppercase)}"


def make_account_number(rng: random.Random) -> str:
    length = rng.randint(12, 16)
    return str(rng.randint(1, 9)) + "".join(rng.choices(string.digits, k=length - 1))


def make_mobile(rng: random.Random) -> str:
    return str(rng.randint(6, 9)) + "".join(rng.choices(string.digits, k=9))


def render_pan(pan: str, style: str, rng: random.Random) -> str:
    """PAN surface forms: plain, spaced letters/digits, or digits spoken."""
    from .numbers import EN_DIGITS, HI_DIGITS

    if style == "plain":
        return pan
    if style in ("grouped", "dashed", "mixed"):
        return " ".join(pan)
    words = HI_DIGITS if style == "spoken_hi" else EN_DIGITS
    return " ".join(words[int(c)] if c.isdigit() else c for c in pan)
