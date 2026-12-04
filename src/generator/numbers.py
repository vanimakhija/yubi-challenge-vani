"""Render numbers the way they appear in speech-to-text transcripts.

Voice-agent transcripts rarely contain clean digit strings. Callers and bots say
"four four one seven", "double four one seven", "chaar chaar ek saat", or
"barah hazaar rupaye". These helpers produce those surface forms so the dataset
exercises detectors on more than plain digits.
"""

from __future__ import annotations

import random

EN_DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
HI_DIGITS = ["shunya", "ek", "do", "teen", "chaar", "paanch", "chhah", "saat", "aath", "nau"]

_EN_ONES = EN_DIGITS + [
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
    "sixteen", "seventeen", "eighteen", "nineteen",
]
_EN_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

# Romanised Hindi number words 0-99. Hindi numbers are irregular, so a lookup
# table is the only reliable way. Spellings follow common Hinglish usage.
HI_0_99 = [
    "shunya", "ek", "do", "teen", "chaar", "paanch", "chhah", "saat", "aath", "nau",
    "das", "gyarah", "barah", "terah", "chaudah", "pandrah", "solah", "satrah", "atharah", "unnis",
    "bees", "ikkis", "baais", "teis", "chaubis", "pachchis", "chhabbis", "sattais", "atthais", "unatis",
    "tees", "ikattis", "battis", "taintis", "chautis", "paintis", "chhattis", "saintis", "adtis", "untalis",
    "chalis", "iktalis", "bayalis", "taintalis", "chavalis", "paintalis", "chhiyalis", "saintalis", "adtalis", "unchas",
    "pachaas", "ikyavan", "bavan", "tirepan", "chauvan", "pachpan", "chhappan", "sattavan", "atthavan", "unsath",
    "saath", "iksath", "basath", "tirsath", "chausath", "painsath", "chhiyasath", "sadsath", "adsath", "unhattar",
    "sattar", "ikhattar", "bahattar", "tihattar", "chauhattar", "pachhattar", "chhihattar", "sathattar", "athhattar", "unasi",
    "assi", "ikyasi", "bayasi", "tirasi", "chaurasi", "pachasi", "chhiyasi", "sattasi", "athasi", "navasi",
    "nabbe", "ikyanve", "banve", "tiranve", "chauranve", "pachanve", "chhiyanve", "sattanve", "atthanve", "ninyanve",
]
assert len(HI_0_99) == 100

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


# ---------------------------------------------------------------- digit strings

def spoken_digits_en(digits: str, rng: random.Random, allow_runs: bool = True) -> str:
    """'4417' -> 'four four one seven' or 'double four one seven'."""
    words: list[str] = []
    i = 0
    while i < len(digits):
        d = digits[i]
        run = 1
        while i + run < len(digits) and digits[i + run] == d:
            run += 1
        word = "oh" if d == "0" and rng.random() < 0.3 else EN_DIGITS[int(d)]
        if allow_runs and run == 3 and rng.random() < 0.6:
            words.append(f"triple {word}")
            i += 3
            continue
        if allow_runs and run >= 2 and rng.random() < 0.6:
            words.append(f"double {word}")
            i += 2
            continue
        words.append(word)
        i += 1
    return " ".join(words)


def spoken_digits_hi(digits: str) -> str:
    """'4417' -> 'chaar chaar ek saat'."""
    return " ".join(HI_DIGITS[int(d)] for d in digits)


def group(digits: str, size: int = 4, sep: str = " ") -> str:
    return sep.join(digits[i:i + size] for i in range(0, len(digits), size))


DIGIT_STYLES = ("plain", "grouped", "dashed", "spoken_en", "spoken_hi", "mixed")


def render_digits(digits: str, style: str, rng: random.Random) -> str:
    """Render a digit string in one of DIGIT_STYLES."""
    if style == "plain":
        return digits
    if style == "grouped":
        return group(digits)
    if style == "dashed":
        return group(digits, sep="-")
    if style == "spoken_en":
        return spoken_digits_en(digits, rng)
    if style == "spoken_hi":
        return spoken_digits_hi(digits)
    if style == "mixed":
        # Digits for the first groups, spoken words for the last one, as
        # happens when ASR picks up some chunks as numerals and some as words.
        groups = [digits[i:i + 4] for i in range(0, len(digits), 4)]
        head = " ".join(groups[:-1])
        tail = spoken_digits_en(groups[-1], rng, allow_runs=False)
        return f"{head} {tail}".strip()
    raise ValueError(f"unknown digit style: {style}")


def pick_digit_style(rng: random.Random, lang: str) -> str:
    """Hinglish calls are more likely to use Hindi digit words."""
    if lang == "hinglish":
        weights = [10, 25, 5, 20, 30, 10]
    else:
        weights = [15, 35, 10, 30, 0, 10]
    return rng.choices(DIGIT_STYLES, weights=weights, k=1)[0]


# ---------------------------------------------------------------- amounts

def indian_commas(n: int) -> str:
    """1234567 -> '12,34,567' (Indian lakh/crore grouping)."""
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts) + "," + tail


def _en_below_100(n: int) -> str:
    if n < 20:
        return _EN_ONES[n]
    tens, ones = divmod(n, 10)
    return _EN_TENS[tens] + (f"-{_EN_ONES[ones]}" if ones else "")


def _en_below_1000(n: int) -> str:
    hundreds, rest = divmod(n, 100)
    parts = []
    if hundreds:
        parts.append(f"{_EN_ONES[hundreds]} hundred")
    if rest:
        if hundreds:
            parts.append("and")
        parts.append(_en_below_100(rest))
    return " ".join(parts)


def words_en(n: int) -> str:
    """Indian-system English words: 125000 -> 'one lakh twenty-five thousand'."""
    if n == 0:
        return "zero"
    parts = []
    for unit, size in (("crore", 10**7), ("lakh", 10**5), ("thousand", 10**3)):
        q, n = divmod(n, size)
        if q:
            parts.append(f"{words_en(q) if q >= 100 else _en_below_100(q)} {unit}")
    if n:
        parts.append(_en_below_1000(n))
    return " ".join(parts)


def words_hi(n: int) -> str:
    """Romanised Hindi words: 12450 -> 'barah hazaar chaar sau pachaas'."""
    if n == 0:
        return "shunya"
    parts = []
    for unit, size in (("crore", 10**7), ("lakh", 10**5), ("hazaar", 10**3), ("sau", 100)):
        q, n = divmod(n, size)
        if q:
            parts.append(f"{words_hi(q) if q >= 100 else HI_0_99[q]} {unit}")
    if n:
        parts.append(HI_0_99[n])
    return " ".join(parts)


def render_amount(n: int, rng: random.Random, lang: str) -> tuple[str, str]:
    """Return (surface_text, style) for a rupee amount."""
    if lang == "hinglish":
        options = [
            ("symbol", f"₹{indian_commas(n)}"),
            ("rs", f"Rs. {indian_commas(n)}"),
            ("digits_word", f"{indian_commas(n)} rupaye"),
            ("words_hi", f"{words_hi(n)} rupaye"),
            ("words_en", f"{words_en(n)} rupees"),
        ]
        weights = [25, 15, 20, 30, 10]
    else:
        options = [
            ("symbol", f"₹{indian_commas(n)}"),
            ("rs", f"Rs. {indian_commas(n)}"),
            ("digits_word", f"{indian_commas(n)} rupees"),
            ("words_en", f"{words_en(n)} rupees"),
        ]
        weights = [30, 25, 15, 30]
    style, text = rng.choices(options, weights=weights, k=1)[0]
    return text, style


# ---------------------------------------------------------------- dates

def ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def year_en(y: int) -> str:
    if 2000 <= y < 2010:
        return "two thousand" + (f" {_EN_ONES[y - 2000]}" if y > 2000 else "")
    hi, lo = divmod(y, 100)
    if lo == 0:
        return f"{_en_below_100(hi)} hundred"
    lo_word = f"oh {_EN_ONES[lo]}" if lo < 10 else _en_below_100(lo)
    return f"{_en_below_100(hi)} {lo_word}"


def year_hi(y: int) -> str:
    if 2000 <= y < 2100:
        return "do hazaar" + (f" {HI_0_99[y - 2000]}" if y > 2000 else "")
    hi, lo = divmod(y, 100)
    return f"{HI_0_99[hi]} sau" + (f" {HI_0_99[lo]}" if lo else "")


def render_date(day: int, month: int, year: int | None, rng: random.Random, lang: str) -> str:
    """Render a calendar date; year=None for due dates said without a year."""
    m = MONTHS[month - 1]
    options = [f"{ordinal(day)} {m}", f"{day} {m}"]
    if year is not None:
        options = [
            f"{ordinal(day)} {m} {year}",
            f"{day:02d}/{month:02d}/{year}",
            f"{_en_below_100(day)} {m} {year_en(year)}",
        ]
        if lang == "hinglish":
            options.append(f"{HI_0_99[day]} {m} {year_hi(year)}")
    elif lang == "hinglish":
        options.append(f"{HI_0_99[day]} {m}")
    else:
        options.append(f"the {ordinal(day)} of {m}")
    return rng.choice(options)
