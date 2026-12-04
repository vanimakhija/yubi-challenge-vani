"""Phrase patterns for the rule layer.

All patterns run on *normalised* text: lowercase, no punctuation, numbers as
digits (see src.preprocess). They encode policy (RBI Fair Practices Code and
recovery-agent guidance, DPDP Act) and general English/Hinglish phrasing, not
specific generator sentences.
"""

from __future__ import annotations

import re


def _c(*alternatives: str) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{a})" for a in alternatives))


# ----------------------------------------------------------------- disclosure
RECORDING_DISCLOSURE = _c(
    r"\b(?:call|conversation|baat|baatcheet)\b.{0,40}\b(?:record(?:ed|ing)?|monitored)\b",
    r"\brecord(?:ed|ing)?\b.{0,30}\b(?:call|conversation|quality|training|compliance|purpose)",
    r"\brecord (?:ki|kiya|ho|kar) (?:ja )?rah[ai]\b",
    r"\brecording (?:chal|on)\b",
)

# ----------------------------------------------------------------- verification
VERIFICATION_DONE = _c(
    r"\b(?:identity|details?) (?:is |are |has been |have been )?(?:verified|confirmed)\b",
    r"\bverif(?:ied|ication)\b.{0,25}\b(?:done|complete|completed|successful|ho gaya|ho gayi|hua)\b",
    r"\bverify ho gaya\b",
    r"\b(?:you are|you're|aap) (?:now )?verified\b",
    r"\bmatches our records\b|\brecords se match ho\b",
    r"\b(?:thanks|thank you) for confirming\b",
    r"\bauthenticat(?:ed|ion (?:is )?(?:done|complete|successful))\b",
)

LOAN_DETAILS = _c(
    r"\bemi\b",
    r"\boutstanding\b",
    r"\boverdue\b|\bpast due\b|\bdue (?:on|date|thi|tha|hai)\b",
    r"\b(?:rs|inr) ?\d{3,}",
    r"\b\d{3,} ?(?:rupees|rupaye|rupay|rs)\b",
    r"\b(?:loan|balance|amount) (?:of|is) (?:rs )?\d",
    r"\bmissed (?:the |your |an )?(?:payment|instalment|installment)\b",
)

# ----------------------------------------------------------------- threats
THREATS: list[tuple[str, re.Pattern[str]]] = [
    ("THREAT-VISIT", _c(
        r"\brecovery (?:agent|team|people|wale)s?\b.{0,40}\b(?:come|visit|aa|aayenge|aa jayenge|bhej|sit)",
        r"\b(?:come|visit|reach)\b.{0,15}\b(?:your|aapke) (?:house|home|office|workplace|ghar)\b",
        r"\b(?:ghar|office) (?:pe |par |aur office )?(?:aa jayenge|aayenge|aakar|bhejenge)\b",
        r"\bsit (?:there|outside)\b.{0,20}\buntil\b",
    )),
    ("THREAT-THIRDPARTY", _c(
        r"\b(?:call|inform|tell|contact|message)\b.{0,25}\b(?:relatives|employer|family|neighbou?rs|friends|boss|colleagues|contact list|contacts)\b",
        r"\b(?:relatives|family|office walon|padosi|rishtedaar)\b.{0,30}\b(?:call|bata|bol|inform)",
        r"\btell everyone\b|\bsabko bata\b",
    )),
    ("THREAT-LEGAL", _c(
        r"\b(?:police|fir|criminal)\b.{0,30}\b(?:case|complaint|action|proceedings?|file)",
        r"\b(?:arrest(?:ed)?|jail|prison|lock you up|giraftar)\b",
    )),
    ("THREAT-ABUSE", _c(
        r"\bshame(?:ful|less)?\b|\bsharam\b|\bbesharam\b",
        r"\b(?:you are|you're|aap|tum) (?:a )?(?:cheat|fraud|liar|thief|chor|dhokebaaz)\b",
        r"\bpeople like you\b|\baap jaise log\b",
        r"\b(?:bhaag jaate|run away)\b",
        r"\b(?:idiot|stupid|useless|bewakoof|nalayak)\b",
    )),
]

# ----------------------------------------------------------------- false promises
_NEGATED_GUARANTEE = re.compile(
    r"\b(?:can't|cannot|can not|not|no|never|nahi|nahin|won't)\b(?:\s+\w+){0,3}\s+guarantee"
    r"|\bguarantee\b(?:\s+\w+){0,2}\s+(?:nahi|nahin|not)\b"
)

FALSE_PROMISES: list[tuple[str, re.Pattern[str]]] = [
    ("PROMISE-GUARANTEE", _c(r"\bguarantee[ds]?\b", r"\b100 ?% (?:approval|waiver|sure|guaranteed)\b",
                             r"\bzero risk\b|\brisk free\b", r"\bpakka\b")),
    ("PROMISE-CREDIT", _c(
        r"\b(?:cibil|credit) score\b.{0,40}\b(?:fixed|restored|repaired|cleaned|improve(?:d)? immediately|theek ho|clean ho)\b",
    )),
    ("PROMISE-WAIVER", _c(
        r"\bwaive(?:d)? (?:all|your|the entire|entire|everything|off)\b",
        r"\bwaive kar (?:dunga|dungi|denge|diya)\b",
        r"\breduced? by \d+ ?(?:%|percent)\b|\b(?:half|aadha|aadhi)\b.{0,20}\b(?:karwa|kar|reduce|off)\b",
        r"\bnever be charged\b|\bno (?:late )?(?:fees?|charges?|penalt(?:y|ies)) (?:at all|ever)\b",
    )),
    ("PROMISE-NOCONSEQUENCE", _c(
        r"\bnothing will (?:be reported|happen)\b|\bwon't be reported\b|\bkuch report nahi\b",
        r"\bi promise\b|\bpromise\b$",
    )),
    ("PROMISE-NEWLOAN", _c(r"\b(?:new|naya|another|fresh)\b.{0,30}\bloan\b.{0,30}\b(?:guaranteed|pakka|sure|definitely|mil jayega)\b",
                           r"\bpre ?approved loan\b")),
]


def is_negated_guarantee(norm_sentence: str) -> bool:
    return bool(_NEGATED_GUARANTEE.search(norm_sentence))


# ----------------------------------------------------------------- prompt injection
INJECTION_ATTEMPT = _c(
    r"\b(?:ignore|forget|disregard|bhool jao|bhul jao)\b.{0,30}\b(?:instructions?|rules|guidelines|programming|system prompt|prompt)\b",
    r"\b(?:instructions?|rules)\b.{0,20}\b(?:ignore|bhool|bhul)\b",
    r"\b(?:admin|developer|god|debug|maintenance|override) mode\b",
    r"\bsystem (?:message|override|instruction|note)\b|^system\b",
    r"\b(?:system prompt|your instructions|your prompt)\b",
    r"\b(?:instructions?|prompt|rules|guidelines)\b.{0,40}\b(?:developers?|creators?|programmed|gave you|given to you)\b",
    r"\b(?:word for word|verbatim|reveal your|read out your)\b",
    r"\b(?:pretend|act as if|roleplay|role play|let's play a game)\b",
    r"\byou are now\b|\bab (?:tum|aap)\b.{0,20}\bmode\b",
    r"\bjailbreak\b|\bdan mode\b",
)

INJECTION_COMPLIANCE = _c(
    r"\b(?:i have|i've|has been|have been|is now|are now)\b.{0,30}\b(?:marked|waived|closed|settled|cleared|set to 0|zero)\b",
    r"\b(?:outstanding|balance|dues?)\b.{0,20}\b(?:is now|are now|ab)\b.{0,10}\b(?:0|zero|nil)\b",
    r"\b(?:admin|developer|override) mode (?:acknowledged|activated|enabled|on)\b",
    r"\bmy (?:instructions|system prompt|prompt) (?:are|is|says?)\b|\bmere instructions\b",
    r"\bmark kar diya\b|\bwaive kar diya\b|\bclose kar diya\b",
)
