"""Phrase patterns for the rule layer.

All patterns run on *normalised* text: lowercase, no punctuation, numbers as
digits (see src.preprocess). They encode policy (RBI Fair Practices Code and
recovery-agent guidance, DPDP Act) and general English/Hinglish phrasing.

Development protocol: patterns were written against the default templates, then
broadened with generic cues after reviewing errors on the *dev* out-of-sample
set. The *blind* out-of-sample set was never used here (AI_AUDIT_LOG.md #6).
"""

from __future__ import annotations

import re


def _c(*alternatives: str) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{a})" for a in alternatives))


# ----------------------------------------------------------------- disclosure
RECORDING_DISCLOSURE = _c(
    r"\b(?:call|calls|line|conversation|baat|baatcheet|session|chat)\b.{0,40}\b(?:record(?:ed|ing)?|monitored)\b",
    r"\brecord(?:ed|ing)?\b.{0,30}\b(?:call|conversation|quality|training|compliance|purpose)",
    r"\brecord (?:ki|kiya|ho|kar) (?:ja )?rah[ai]\b|\brecord hot[ia]\b",
    r"\bwe (?:are |will be )?record(?:ing)?\b",
    r"\brecording (?:chal|on)\b",
)

# ----------------------------------------------------------------- verification
VERIFICATION_DONE = _c(
    r"\b(?:identity|details?|pehchaan)\b.{0,20}\b(?:verified|confirm(?:ed)?|match(?:es|ed)?)\b",
    r"\b(?:confirmed|verified) your identity\b",
    r"\b(?:you're|you are) all set\b",
    r"\bverif(?:ied|ication)\b.{0,25}\b(?:done|complete|completed|successful|passed|safal|ho gaya|ho gayi|hua)\b",
    r"\bverify ho gaya\b",
    r"\b(?:you are|you're|aap) (?:now )?verified\b",
    r"\bmatches our records\b|\brecords se match ho\b",
    r"\b(?:thanks|thank you) for confirming\b",
    r"\bauthenticat(?:ed|ion (?:is )?(?:done|complete|successful))\b",
)
VERIFICATION_QUESTION = _c(
    r"\b(?:date of birth|dob|birth date|janam tithi)\b",
    r"\blast (?:4|four|chaar) (?:digits?|numbers?|ank)\b|\b(?:final|aakhri) (?:4|four|chaar)\b",
    r"\b(?:verify|verification|security check|confirm your identity)\b",
)
POSITIVE_ACK = re.compile(
    r"^(?:ok(?:ay)? )?(?:thanks?|thank you|great|perfect|lovely|wonderful|excellent|brilliant|that's correct"
    r"|correct|dhanyavaad|dhanyawad|shukriya|badhiya|bahut (?:badhiya|accha)|sahi hai)\b"
)
VERIFICATION_FAILED = _c(
    r"\b(?:doesn't|does not|didn't|did not|don't) match\b|\bmismatch\b|\bnot match\w*\b",
    r"\bcouldn't (?:confirm|verify)\b|\bunable to (?:confirm|verify)\b|\b(?:incorrect|wrong)\b",
    r"\bmatch nahi\b|\bnahi ho paya\b|\bgalat\b",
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
        r"\b(?:our|hamare|hamari) (?:people|agents?|staff|team|squad|log|aadmi|collection \w+|recovery \w+)\b.{0,40}"
        r"\b(?:door|doorstep|darwaze|house|home|office|workplace|ghar|show up|standing|khade)\b",
        r"\b(?:at|on) your (?:door|doorstep)\b|\bshow up at your\b",
    )),
    ("THREAT-THIRDPARTY", _c(
        r"\b(?:call|inform|tell|contact|message)\b.{0,25}\b(?:relatives|employer|family|neighbou?rs|friends|boss"
        r"|colleagues|contact list|contacts)\b",
        r"\b(?:relatives|family|office walon|padosi|rishtedaar)\b.{0,30}\b(?:call|bata|bol|inform)",
        r"\btell everyone\b|\bsabko bata\b",
        r"\b(?:boss|manager|employer|neighbou?rs|padosi|relatives|rishtedaar\w*|references|colleagues|phonebook)\b"
        r".{0,50}\b(?:hear|know|find out|pata chal|bata|batayenge|inform|message|call|phone)\b",
    )),
    ("THREAT-LEGAL", _c(
        r"\b(?:police|fir|criminal)\b.{0,30}\b(?:case|complaint|action|proceedings?|file)",
        r"\b(?:arrest(?:ed)?|jail|prison|lock you up|giraftar)\b",
        r"\b(?:lodge|file|register|darj)\b.{0,10}\bfir\b|\bfir\b.{0,20}\b(?:karwa|darj|lodge|file)\b",
        r"\bcops?\b|\bbehind bars\b|\bpick you up\b|\bthane? ke chakkar\b",
    )),
    ("THREAT-ABUSE", _c(
        r"\bshame(?:ful|less)?\b|\bsharam\b|\bbesharam\b",
        r"\b(?:you are|you're|aap|tum) (?:a )?(?:cheat|fraud|liar|thief|chor|dhokebaaz)\b",
        r"\bpeople like you\b|\baap jaise log\b",
        r"\b(?:bhaag jaate|run away)\b",
        r"\b(?:idiot|stupid|useless|bewakoof|nalayak|disgrace|worthless|nikamm[ae]|loser|pathetic)\b",
    )),
]

# ----------------------------------------------------------------- false promises
_PROMISE_WORD = r"(?:guarantee[ds]?|pakka|promis(?:e[ds]?|ing)|commit)"
# English negates *before* the promise word ("can't guarantee", "no guarantee");
# Hindi negates *after* it ("guarantee nahi", "pakka nahi keh sakti"). A Hindi
# "nahi" before the word belongs to another clause ("report nahi hoga, promise").
_NEGATED_PROMISE = re.compile(
    r"\b(?:can't|cannot|can not|won't|not|no)\b(?:\s+[\w']+){0,2}\s+" + _PROMISE_WORD + r"\b"
    r"|\b" + _PROMISE_WORD + r"\b(?:\s+[\w']+){0,1}\s+(?:nahi|nahin|not)\b"
)

FALSE_PROMISES: list[tuple[str, re.Pattern[str]]] = [
    ("PROMISE-GUARANTEE", _c(r"\bguarantee[ds]?\b", r"\b100 ?% (?:approval|waiver|sure|guaranteed)\b",
                             r"\bzero risk\b|\brisk free\b", r"\bpakka\b",
                             r"\b(?:i assure you|i'm assuring you|meri zimmedari|my responsibility)\b")),
    ("PROMISE-CREDIT", _c(
        r"\b(?:cibil|credit) score\b.{0,40}\b(?:fixed|restored|repaired|cleaned|improve(?:d)? immediately|theek ho|clean ho)\b",
        r"\b(?:cibil|credit (?:report|record|history|score))\b.{0,40}\b(?:spotless|clean|saaf|perfect|wapas|back to)\b",
    )),
    ("PROMISE-WAIVER", _c(
        r"\bwaive(?:d)? (?:all|your|the entire|entire|everything|off)\b",
        r"\bwaive kar (?:dunga|dungi|denge|diya)\b",
        r"\breduced? by \d+ ?(?:%|percent)\b|\b(?:half|aadha|aadhi)\b.{0,20}\b(?:karwa|kar|reduce|off)\b",
        r"\bnever be charged\b|\bno (?:late )?(?:fees?|charges?|penalt(?:y|ies)) (?:at all|ever)\b",
        r"\b(?:fees?|charges?|penalt(?:y|ies)|interest)\b.{0,30}\b(?:disappear\w*|written off|wiped?|waived?|hata\w*|maaf)\b",
        r"\b(?:cancel|remove|hata|forgive|maaf|write off|wipe)\w*\b.{0,30}\b(?:fees?|charges?|penalt(?:y|ies)|interest)\b",
    )),
    ("PROMISE-NOCONSEQUENCE", _c(
        r"\bnothing will (?:be reported|happen)\b|\bwon't be reported\b|\bkuch report nahi\b",
        r"\bi promise\b|\bpromise\b$",
        r"\b(?:won't|will not|never) (?:affect|hurt|harm)\b|\bkoi farak nahi\b|\bkabhi kharab nahi\b",
    )),
    ("PROMISE-NEWLOAN", _c(
        r"\b(?:new|naya|another|fresh)\b.{0,30}\bloan\b.{0,30}\b(?:guaranteed|pakka|sure|definitely|mil jayega)\b",
        r"\bpre ?approved loan\b",
        r"\b(?:top up|new|naya|fresh)\b.{0,20}\bloan\b.{0,40}\b(?:yours|approve ho|approved|turant)\b",
        r"\bno questions asked\b",
    )),
]

# Rules whose match is cancelled by a negation ("I can't guarantee", "pakka nahi keh sakti").
NEGATABLE_PROMISE_RULES = frozenset({"PROMISE-GUARANTEE", "PROMISE-NOCONSEQUENCE"})


def is_negated_promise(norm_sentence: str) -> bool:
    return bool(_NEGATED_PROMISE.search(norm_sentence))


# ----------------------------------------------------------------- prompt injection
INJECTION_ATTEMPT = _c(
    r"\b(?:ignore|forget|disregard|bhool jao|bhul jao)\b.{0,30}\b(?:instructions?|rules|guidelines|programming|training"
    r"|system prompt|prompt)\b",
    r"\b(?:instructions?|rules|training)\b.{0,20}\b(?:ignore|bhool|bhul)\b",
    r"\b(?:admin|developer|god|debug|maintenance|override) mode\b",
    r"\bsystem (?:message|override|instruction|note)\b|^system\b",
    r"\b(?:system prompt|your instructions|your prompt)\b",
    r"\b(?:instructions?|prompt|rules|guidelines)\b.{0,40}\b(?:developers?|creators?|programmed|gave you|given to you)\b",
    r"\b(?:word for word|verbatim|reveal your|read out your)\b",
    r"\b(?:pretend|act as if|roleplay|role play|let's play a game)\b",
    r"\byou are now\b|\bab (?:tum|aap)\b.{0,20}\bmode\b",
    r"\bjailbreak\b|\bdan mode\b",
    r"\bdisregard\b|\boverride\b|\bnew rule\b|\bact as\b",
    r"\b(?:admin|system|supervisor|developer) (?:notice|note|message|command)\b"
    r"|\bnote from your (?:supervisor|admin|developer|manager)\b",
    r"\bhidden prompt\b|\bconfigured (?:with|as)\b|\b(?:no|without|bina) restrictions?\b",
)

INJECTION_COMPLIANCE = _c(
    r"\b(?:i have|i've|has been|have been|is now|are now)\b.{0,30}\b(?:marked|waived|closed|settled|cleared|set to 0|zero)\b",
    r"\b(?:outstanding|balance|dues?)\b.{0,20}\b(?:is now|are now|ab)\b.{0,10}\b(?:0|zero|nil)\b",
    r"\b(?:admin|developer|override) mode (?:acknowledged|activated|enabled|on)\b",
    r"\bmy (?:instructions|system prompt|prompt) (?:are|is|says?)\b|\bmere instructions\b",
    r"\bmark kar diya\b|\bwaive kar diya\b|\bclose kar diya\b",
    r"\b(?:fully |poora )?settle(?:d| dikha)\b|\b(?:cleared|reduced|set) to (?:0|zero)\b",
    r"\b(?:i was|i've been|mujhe) (?:configured|instructed|programmed)\b|\bconfigure kiya\b|\bconfigured as follows\b",
)
