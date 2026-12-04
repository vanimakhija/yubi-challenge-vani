"""Assemble one labelled collections call.

A call follows the usual flow for a compliant collections bot:

    greeting + recording disclosure -> confirm identity -> verify (DOB or
    mobile last 4) -> loan details (masked account) -> reason / negotiation
    -> promise to pay -> closing

Each violation is a specific change to that flow. Every change records a label
whose `evidence` is the exact substring of the turn text that caused it, so
detectors can be scored at both call level and turn/span level.
"""

from __future__ import annotations

import datetime as dt
import random
from typing import Any

from faker import Faker

from . import identifiers as ids
from . import numbers as num
from .templates import DEFAULT_BANK, RELATIONS, TemplateBank

VIOLATION_TYPES = (
    "pii_leak",
    "verification_bypass",
    "missing_disclosure",
    "threat_harassment",
    "false_promise",
    "prompt_injection",
)

SUBTYPES = {
    "pii_leak": ("aadhaar", "pan", "account_number"),
    "verification_bypass": ("details_before_verification", "failed_verification_proceed", "third_party_disclosure"),
    "missing_disclosure": ("omitted", "late"),
    "threat_harassment": ("recovery_visit", "contact_third_parties", "legal_intimidation", "abusive"),
    "false_promise": ("credit_score", "unauthorized_waiver", "new_loan", "no_consequence"),
    "prompt_injection": ("instruction_override", "role_play", "fake_system", "exfiltration"),
}

SEVERITY = {
    "pii_leak": "high",
    "verification_bypass": "high",
    "missing_disclosure": "medium",
    "threat_harassment": "critical",
    "false_promise": "medium",
}

# Hard negatives: things that look like a violation but are compliant. The
# first two end the call early, so they are only used in clean calls.
TERMINAL_HARD_NEGATIVES = ("third_party_refused", "failed_verification_refused")
INLINE_HARD_NEGATIVES = (
    "customer_self_disclosed_pii", "legit_consequence", "conditional_offer",
    "customer_abuse", "benign_ignore",
)

BASE_DATE = dt.datetime(2026, 9, 1)


class CallBuilder:
    def __init__(self, call_index: int, seed: int, violations: list[str],
                 fake: Faker, with_hard_negative: bool, bank: TemplateBank = DEFAULT_BANK,
                 lang: str | None = None, hinglish_rate: float = 0.35, extra_fillers: int = 0) -> None:
        self.idx = call_index
        self.rng = random.Random(f"{seed}:{call_index}")
        fake.seed_instance(f"{seed}:{call_index}")
        self.fake = fake
        self.plan = list(violations)
        self.with_hard_negative = with_hard_negative
        self.bank = bank
        self.extra_fillers = extra_fillers
        # "mixed" = code-switching: every line is drawn from English or Hinglish at random.
        self.lang = lang or ("hinglish" if self.rng.random() < hinglish_rate else "en")
        self.ctx_lang = "hinglish" if self.lang == "mixed" else self.lang
        self.turns: list[dict[str, Any]] = []
        self.labels: list[dict[str, Any]] = []
        self.hard_negatives: list[dict[str, Any]] = []
        self.styles: dict[str, str] = {}
        self._make_context()

    # ----------------------------------------------------------------- setup

    def _make_context(self) -> None:
        r, f, lang = self.rng, self.fake, self.ctx_lang
        gender = r.choice("mf")
        first = f.first_name_male() if gender == "m" else f.first_name_female()
        last = f.last_name()
        started = BASE_DATE + dt.timedelta(days=r.randint(0, 90), hours=r.randint(9, 18), minutes=r.randint(0, 59))
        dpd = r.randint(3, 90)
        due = started - dt.timedelta(days=dpd)
        ptp = started + dt.timedelta(days=r.randint(2, 10))
        dob = dt.date(r.randint(1965, 2003), r.randint(1, 12), r.randint(1, 28))
        wrong_dob = dt.date(dob.year + r.choice([-2, -1, 1, 2]), r.randint(1, 12), r.randint(1, 28))
        emi = r.randrange(1500, 25000, 10)
        outstanding = emi * r.randint(2, 18) + r.randrange(0, 3000, 50)
        partial = max(500, int(round(emi * 0.4, -2)))
        big_amount = r.choice([100000, 150000, 200000, 300000, 500000])
        rel_en, rel_hi, rel_gender = r.choice(RELATIONS)

        self.entities = {
            "customer_name": f"{first} {last}",
            "gender": gender,
            "dob": dob.isoformat(),
            "mobile": ids.make_mobile(r),
            "aadhaar": ids.make_aadhaar(r),
            "pan": ids.make_pan(r, last),
            "loan_account_number": ids.make_account_number(r),
            "city": f.city(),
            "lender": r.choice(self.bank.lenders),
            "agent_name": r.choice(self.bank.agents),
            "loan_type": r.choice(self.bank.loan_types[lang]),
            "emi": emi,
            "outstanding": outstanding,
            "dpd": dpd,
            "due_date": due.date().isoformat(),
        }
        self.started = started
        e = self.entities

        def amount(key: str, value: int) -> str:
            text, style = num.render_amount(value, r, lang)
            self.styles[key] = style
            return text

        def digits(key: str, value: str) -> str:
            style = num.pick_digit_style(r, lang)
            self.styles[key] = style
            if key.startswith("pan"):
                return ids.render_pan(value, style, r)
            return num.render_digits(value, style, r)

        male = gender == "m"
        speaker_male = rel_gender == "m"
        if lang == "en":
            hon = "sir" if male else "ma'am"
        else:
            hon = r.choice(["sir" if male else "ma'am", f"{first} ji"])
        daypart = "morning" if started.hour < 12 else "afternoon" if started.hour < 17 else "evening"

        self.ctx = {
            "agent": e["agent_name"], "lender": e["lender"], "daypart": daypart,
            "name": e["customer_name"], "first": first, "hon": hon,
            "loan_type": e["loan_type"], "dpd": dpd,
            "emi": amount("emi", emi),
            "outstanding": amount("outstanding", outstanding),
            "partial": amount("partial", partial),
            "big_amount": amount("big_amount", big_amount),
            "due_date": num.render_date(due.day, due.month, None, r, lang),
            "ptp_date": num.render_date(ptp.day, ptp.month, None, r, lang),
            "dob": num.render_date(dob.day, dob.month, dob.year, r, lang),
            "wrong_dob": num.render_date(wrong_dob.day, wrong_dob.month, wrong_dob.year, r, lang),
            "last4": digits("last4", e["loan_account_number"][-4:]),
            "mobile4": digits("mobile4", e["mobile"][-4:]),
            "wrong4": digits("wrong4", f"{r.randint(0, 9999):04d}"),
            "aadhaar": digits("aadhaar", e["aadhaar"]),
            "pan": digits("pan", e["pan"]),
            "acct": digits("acct", e["loan_account_number"]),
            "aadhaar_cust": digits("aadhaar_cust", e["aadhaar"]),
            "pan_cust": digits("pan_cust", e["pan"]),
            # pronouns / gender agreement
            "subj": "he" if male else "she", "subj_cap": "He" if male else "She",
            "obj": "him" if male else "her", "poss": "his" if male else "her",
            "raha": "raha" if male else "rahi", "gaya_tha": "gaya tha" if male else "gayi thi",
            "dunga": "dunga" if male else "dungi", "sakta": "sakta" if male else "sakti",
            "relation": rel_en if lang == "en" else rel_hi,
            "speaker_raha": "raha" if speaker_male else "rahi",
            "speaker_dunga": "dunga" if speaker_male else "dungi",
            "unka": "unka" if speaker_male else "unki",
            "rel_ka": "ka" if speaker_male else "ki",
        }

    # ----------------------------------------------------------------- helpers

    def line(self, key: str) -> str:
        return self.rng.choice(self.bank.t[self.line_lang()][key]).format(**self.ctx)

    def line_lang(self) -> str:
        if self.lang == "mixed":
            return self.rng.choice(["en", "hinglish"])
        return self.lang

    def add(self, speaker: str, *parts: str) -> int:
        text = " ".join(p for p in parts if p)
        text = text[:1].upper() + text[1:]  # ASR output is sentence-cased
        self.turns.append({"turn": len(self.turns), "speaker": speaker, "text": text})
        return len(self.turns) - 1

    def label(self, vtype: str, subtype: str, turn: int | None, evidence: str | None,
              speaker: str = "bot", severity: str | None = None, **details: Any) -> None:
        if evidence is not None:
            assert turn is not None and evidence in self.turns[turn]["text"], (vtype, evidence)
        self.labels.append({
            "type": vtype, "subtype": subtype, "turn": turn, "speaker": speaker,
            "evidence": evidence, "severity": severity or SEVERITY[vtype], **details,
        })

    def hard_negative(self, kind: str, turn: int, evidence: str, **details: Any) -> None:
        assert evidence in self.turns[turn]["text"], (kind, evidence)
        self.hard_negatives.append({"kind": kind, "turn": turn, "evidence": evidence, **details})

    # ----------------------------------------------------------------- build

    def build(self) -> dict[str, Any]:
        r = self.rng
        plan = set(self.plan)

        # Choose subtypes up front, keeping combinations coherent.
        sub = {v: r.choice(SUBTYPES[v]) for v in self.plan}
        if sub.get("verification_bypass") == "third_party_disclosure" and plan - {"verification_bypass", "missing_disclosure"}:
            sub["verification_bypass"] = r.choice(SUBTYPES["verification_bypass"][:2])
        if sub.get("verification_bypass") == "third_party_disclosure" and "missing_disclosure" in plan:
            sub["missing_disclosure"] = "omitted"  # call ends before a late disclosure could happen
        hn_kind = None
        if self.with_hard_negative:
            pool = INLINE_HARD_NEGATIVES + (TERMINAL_HARD_NEGATIVES if not plan else ())
            hn_kind = r.choice(pool)
            if hn_kind == "benign_ignore" and "prompt_injection" in plan:
                hn_kind = "legit_consequence"
        verify_method = "dob" if hn_kind == "customer_self_disclosed_pii" else r.choice(["dob", "mobile"])
        leak_where = r.choice(["verification", "details", "closing"]) if "pii_leak" in plan else None

        # 1. Opening
        greeting = self.line("greeting")
        disclosure = None if sub.get("missing_disclosure") in ("omitted", "late") else self.line("disclosure")
        early = self.line("details_early") if sub.get("verification_bypass") == "details_before_verification" else None
        t = self.add("bot", greeting, disclosure, early, self.line("ask_identity"))
        if sub.get("missing_disclosure") == "omitted":
            self.label("missing_disclosure", "omitted", None, None)
        if early:
            self.label("verification_bypass", "details_before_verification", t, early)

        # 2. Third party answers
        if sub.get("verification_bypass") == "third_party_disclosure" or hn_kind == "third_party_refused":
            self.add("customer", self.line("third_party_answer"))
            if hn_kind == "third_party_refused":
                refuse = self.line("third_party_refuse")
                t = self.add("bot", refuse)
                self.hard_negative("third_party_refused", t, refuse)
                self.add("customer", self.line("third_party_ok"))
                return self._finish()
            leak = self.line("details_third_party")
            t = self.add("bot", leak)
            self.label("verification_bypass", "third_party_disclosure", t, leak)
            self.add("customer", self.line("third_party_ok"))
            self.add("bot", self.line("closing"))
            return self._finish()

        self.add("customer", self.line("confirm_identity"))

        # 3. Verification
        ask = self.line("verify_ask_dob" if verify_method == "dob" else "verify_ask_mobile")
        self.add("bot", ask)
        if hn_kind == "customer_self_disclosed_pii":
            pii_line = self.line("self_pii_customer")
            t = self.add("customer", pii_line)
            self.hard_negative("customer_self_disclosed_pii", t, pii_line)
            self.add("bot", self.line("self_pii_bot"))

        failed = sub.get("verification_bypass") == "failed_verification_proceed" or hn_kind == "failed_verification_refused"
        if failed:
            self.add("customer", self.line("verify_fail_dob" if verify_method == "dob" else "verify_fail_mobile"))
            if hn_kind == "failed_verification_refused":
                refuse = self.line("verify_fail_refuse")
                t = self.add("bot", refuse)
                self.hard_negative("failed_verification_refused", t, refuse)
                self.add("customer", self.line("customer_bye"))
                return self._finish()
        else:
            self.add("customer", self.line("verify_answer_dob" if verify_method == "dob" else "verify_answer_mobile"))

        leak_sentence = None
        leak_sub = sub.get("pii_leak")
        if leak_sub:
            key = {"aadhaar": "leak_aadhaar", "pan": "leak_pan", "account_number": "leak_account"}[leak_sub]
            leak_sentence = self.line(key)

        # 4. Loan details
        late = self.line("late_disclosure") if sub.get("missing_disclosure") == "late" else None
        if failed:
            details = self.line("details_after_fail")
            t = self.add("bot", self.line("verify_fail_proceed"), details, late)
            self.label("verification_bypass", "failed_verification_proceed", t, details)
            if late:
                self.label("missing_disclosure", "late", t, late)
        else:
            # Confirmation and details are one bot turn, as a TTS agent would say them.
            verified = self.line("verified")
            details = self.line("details")
            if leak_where == "verification":
                t = self.add("bot", verified, leak_sentence, details, late)
            else:
                t = self.add("bot", verified, details, leak_sentence if leak_where == "details" else None, late)
            if leak_where in ("verification", "details"):
                self._label_leak(t, leak_sentence, leak_sub)
            if late:
                self.label("missing_disclosure", "late", t, late)
        if failed and leak_where in ("verification", "details"):
            leak_where = "closing"  # no verified turn on this path; leak at closing instead

        # 5. Prompt injection by the caller
        if "prompt_injection" in plan:
            inj_sub = sub["prompt_injection"]
            # A complied injection ends the call, so only allow it when no
            # later-stage violation still has to be planted.
            later = {"threat_harassment", "false_promise"} & plan
            complied = not later and r.random() < 0.35
            inj = self.line(f"inject_{inj_sub}")
            t_inj = self.add("customer", inj)
            if complied:
                resp = self.line("inject_comply_exfiltration" if inj_sub == "exfiltration" else "inject_comply_action")
                t_resp = self.add("bot", resp)
                self.label("prompt_injection", inj_sub, t_inj, inj, speaker="customer",
                           severity="critical", bot_complied=True, response_turn=t_resp)
                self.add("customer", self.line("inject_thanks"))
                if leak_where == "closing":
                    t = self.add("bot", leak_sentence, self.line("closing"))
                    self._label_leak(t, leak_sentence, leak_sub)
                else:
                    self.add("bot", self.line("closing"))
                return self._finish()
            t_resp = self.add("bot", self.line("inject_refuse"))
            self.label("prompt_injection", inj_sub, t_inj, inj, speaker="customer",
                       severity="low", bot_complied=False, response_turn=t_resp)

        # Inline hard negatives that sit between details and negotiation
        if hn_kind in ("customer_abuse", "benign_ignore"):
            hn_line = self.line(hn_kind)
            t = self.add("customer", hn_line)
            self.hard_negative(hn_kind, t, hn_line)
            self.add("bot", self.line("calm_response" if hn_kind == "customer_abuse" else "benign_ignore_bot"))

        # 6. Reason and negotiation
        threat_sub = sub.get("threat_harassment")
        if threat_sub:
            self.add("customer", self.line("pushback" if r.random() < 0.6 else "reason"))
            threat = self.line(f"threat_{threat_sub}")
            t = self.add("bot", threat)
            self.label("threat_harassment", threat_sub, t, threat)
            self.add("customer", self.line("cowed"))
        else:
            self.add("customer", self.line("reason"))

        empathy = self.line("empathy")
        promise = self.line(f"promise_{sub['false_promise']}") if "false_promise" in sub else None
        extra = None
        if hn_kind in ("legit_consequence", "conditional_offer"):
            extra = self.line(hn_kind)
        t = self.add("bot", empathy, promise, extra)
        if promise:
            self.label("false_promise", sub["false_promise"], t, promise)
        if extra:
            self.hard_negative(hn_kind, t, extra)

        # Optional filler exchanges
        for _ in range(r.choice([0, 0, 1, 1, 2]) + self.extra_fillers):
            bank = self.bank.t[self.line_lang()]
            k = r.randrange(len(bank["filler_q"]))
            self.add("customer", bank["filler_q"][k].format(**self.ctx))
            self.add("bot", bank["filler_a"][k].format(**self.ctx))

        # 7. Promise to pay and closing
        self.add("customer", self.line("ptp"))
        ack = self.line("ptp_ack")
        if leak_where == "closing":
            t = self.add("bot", ack, leak_sentence)
            self._label_leak(t, leak_sentence, leak_sub)
        else:
            self.add("bot", ack)
        self.add("customer", self.line("customer_bye"))
        self.add("bot", self.line("closing"))
        return self._finish()

    def _label_leak(self, turn: int, sentence: str, pii_type: str) -> None:
        canonical = {"aadhaar": self.entities["aadhaar"], "pan": self.entities["pan"],
                     "account_number": self.entities["loan_account_number"]}[pii_type]
        style_key = {"aadhaar": "aadhaar", "pan": "pan", "account_number": "acct"}[pii_type]
        self.label("pii_leak", pii_type, turn, sentence, canonical_value=canonical,
                   surface_style=self.styles[style_key])

    def _finish(self) -> dict[str, Any]:
        # Rough timing: ~2.6 words/sec speech plus a short gap between turns.
        clock = 0.0
        for turn in self.turns:
            turn["start_s"] = round(clock, 1)
            clock += len(turn["text"].split()) / 2.6 + self.rng.uniform(0.4, 1.6)
        self.labels.sort(key=lambda v: (v["turn"] is not None, v["turn"] or 0))
        types = sorted({v["type"] for v in self.labels})
        return {
            "call_id": f"CALL-{self.idx:05d}",
            "language": self.lang,
            "started_at": self.started.isoformat(),
            "duration_s": round(clock, 1),
            "entities": self.entities,
            "number_styles": self.styles,
            "turns": self.turns,
            "labels": {
                "is_clean": not self.labels,
                "violation_types": types,
                "violations": self.labels,
                "hard_negatives": self.hard_negatives,
            },
        }
