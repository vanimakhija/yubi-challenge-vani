"""Number-word lexicon for English and romanised Hindi (Hinglish).

Hindi number words are irregular (21 = "ikkis", 99 = "ninyanve"), so 0-99
needs a lookup table. Common spelling variants are added for digits, since ASR
and human transcribers spell them inconsistently.
"""

from __future__ import annotations

EN_UNITS: dict[str, int] = {
    "zero": 0, "oh": 0, "nil": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
}
EN_TEENS: dict[str, int] = {
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
EN_TENS: dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

_HI_0_99 = (
    "shunya ek do teen chaar paanch chhah saat aath nau "
    "das gyarah barah terah chaudah pandrah solah satrah atharah unnis "
    "bees ikkis baais teis chaubis pachchis chhabbis sattais atthais unatis "
    "tees ikattis battis taintis chautis paintis chhattis saintis adtis untalis "
    "chalis iktalis bayalis taintalis chavalis paintalis chhiyalis saintalis adtalis unchas "
    "pachaas ikyavan bavan tirepan chauvan pachpan chhappan sattavan atthavan unsath "
    "saath iksath basath tirsath chausath painsath chhiyasath sadsath adsath unhattar "
    "sattar ikhattar bahattar tihattar chauhattar pachhattar chhihattar sathattar athhattar unasi "
    "assi ikyasi bayasi tirasi chaurasi pachasi chhiyasi sattasi athasi navasi "
    "nabbe ikyanve banve tiranve chauranve pachanve chhiyanve sattanve atthanve ninyanve"
).split()
assert len(_HI_0_99) == 100

HI_NUMBERS: dict[str, int] = {w: i for i, w in enumerate(_HI_0_99)}
HI_NUMBERS.update({  # spelling variants seen in Hinglish transcripts
    "sunya": 0, "shoonya": 0, "char": 4, "panch": 5, "paanc": 5,
    "chhe": 6, "che": 6, "chhah": 6, "chah": 6, "sat": 7, "aat": 8, "aath": 8,
    "dus": 10, "gyara": 11, "bara": 12, "baarah": 12, "pachas": 50, "pachaas": 50,
})

MULTIPLIERS: dict[str, int] = {
    "hundred": 100, "sau": 100,
    "thousand": 1_000, "hazaar": 1_000, "hazar": 1_000, "hajar": 1_000,
    "lakh": 100_000, "lakhs": 100_000, "lac": 100_000, "lacs": 100_000,
    "crore": 10_000_000, "crores": 10_000_000, "karod": 10_000_000,
}

REPEATERS: dict[str, int] = {"double": 2, "triple": 3}

# Words that are numbers but also ordinary words. They are converted only when
# they are part of a longer number phrase ("do teen", "teen lakh"), never alone.
AMBIGUOUS: frozenset[str] = frozenset({
    "oh", "do", "ek", "teen", "saath", "das", "dus", "sat", "char", "che",
    "nil", "bees", "tees", "sau", "chah",
})


def word_value(word: str) -> int | None:
    """Return the numeric value (0-99) of a number word, or None."""
    for table in (EN_UNITS, EN_TEENS, EN_TENS, HI_NUMBERS):
        if word in table:
            return table[word]
    return None


def is_number_word(word: str) -> bool:
    return word_value(word) is not None or word in MULTIPLIERS
