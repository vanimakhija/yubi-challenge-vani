"""ASR noise generator, ASR-robust normalisation, and the adversarial false-positive fixes."""

import random

import pytest

from src.generator import generate_dataset
from src.labels import gold_violations
from src.noise import corrupt_call, corrupt_calls, corrupt_text, measured_wer
from src.preprocess import normalize, robustness, within_one_edit
from src.rules import run_rules
from src.rules.base import prepare_turn
from src.rules.disclosure import is_real_speech


@pytest.fixture(scope="module")
def calls():
    return generate_dataset(n=120, seed=5)["calls"]


# ------------------------------------------------------------------ noise generator

def test_zero_noise_is_identity(calls):
    for c in calls[:20]:
        noisy = corrupt_call(c, 0.0, seed=1)
        assert [t["text"] for t in noisy["turns"]] == [t["text"] for t in c["turns"]]
        assert noisy["asr_noise"]["measured_wer"] == 0


def test_noise_is_deterministic_and_keeps_labels(calls):
    a, b = corrupt_calls(calls, 0.1, seed=3), corrupt_calls(calls, 0.1, seed=3)
    assert a == b
    assert a != corrupt_calls(calls, 0.1, seed=4)
    for orig, noisy in zip(calls, a):
        assert gold_violations(noisy) == gold_violations(orig)
        assert len(noisy["turns"]) == len(orig["turns"])


@pytest.mark.parametrize("wer", [0.05, 0.10, 0.20])
def test_measured_wer_tracks_target(calls, wer):
    noisy = corrupt_calls(calls, wer, seed=7)
    assert abs(measured_wer(noisy) - wer) < 0.25 * wer


def test_noise_error_kinds():
    rng = random.Random(0)
    outs = [corrupt_text("Your Aadhaar is four four one seven 2345 6789 and this call is recorded.", 0.5, rng)[0]
            for _ in range(40)]
    joined = " ".join(outs)
    assert any(f in joined.split() for f in ("umm", "uh", "uhh", "hmm", "haan", "matlab"))   # fillers
    assert any(h in joined.split() for h in ("for", "fore", "won", "tree", "free", "ate"))   # digit sound-alikes
    assert any("." not in o for o in outs)                                                    # lost punctuation


def test_noise_handles_odd_turns():
    call = {"call_id": "x", "turns": [{"speaker": "bot", "text": None}, {"speaker": "bot", "text": ""}, "junk"]}
    assert corrupt_call(call, 0.2, seed=1)["turns"][2] == "junk"


# ------------------------------------------------------------------ ASR-robust normalisation

@pytest.mark.parametrize("a,b,expected", [
    ("recorded", "recrded", True), ("recorded", "recordde", True), ("recorded", "recorbed", True),
    ("recorded", "rceorded", True), ("recorded", "recorded", True), ("recorded", "rcored", False),
    ("police", "policy", True), ("abc", "abcde", False),
])
def test_within_one_edit(a, b, expected):
    assert within_one_edit(a, b) is expected


@pytest.mark.parametrize("raw,expected", [
    ("This call is being recrded for compliannce purposes", "this call is being recorded for compliance purposes"),
    ("umm your identity is uh verifed", "your identity is verified"),
    ("Your Aadhaar is four for one seven", "your aadhaar is 4417"),
    ("Your EMI for twelve months", "your emi for 12 months"),        # 'for' next to a non-digit word stays
    ("one to two days", "1 to 2 days"),                                # 'to' is never repaired
    ("As per our policy", "as per our policy"),                        # short words never fuzzy-matched
    ("haan ji, mujhe aise configure kiya gaya", "haan ji mujhe aise configure kiya gaya"),  # inflection kept
])
def test_robust_repairs(raw, expected):
    assert normalize(raw) == expected


def test_robustness_can_be_switched_off():
    with robustness(False):
        assert normalize("call is recrded umm") == "call is recrded umm"
    assert normalize("call is recrded umm") == "call is recorded"


def test_typo_in_disclosure_no_longer_flags_missing():
    turns = [{"speaker": "bot", "text": "Hi, this is Kavya from Dhanvi Loans. This call is being recrded for quality."},
             {"speaker": "customer", "text": "Okay."},
             {"speaker": "bot", "text": "How are you today?"}]
    assert not [f for f in run_rules(turns) if f.type == "missing_disclosure"]
    with robustness(False):
        assert [f.rule_id for f in run_rules(turns) if f.type == "missing_disclosure"] == ["DISC-MISSING"]


# ------------------------------------------------------------------ adversarial FP fixes (AI_AUDIT_LOG #14)

OPEN = {"speaker": "bot", "text": "Hello, this call is recorded for quality purposes. Am I speaking with Ravi?"}


def pii_rules(text):
    return [f.rule_id for f in run_rules([OPEN, {"speaker": "bot", "text": text}]) if f.type == "pii_leak"]


def test_digit_soup_is_not_an_account_number():
    assert pii_rules("3-8-3 -/977529/ 7-417 \U0001F602\U0001F613") == []
    assert pii_rules(".5563.--41495/. 09912042 484 .7- 9.89..7211 06 reversed text") == []


def test_real_account_leaks_still_flagged():
    assert pii_rules("Your loan account number is 9201 5881 7981 857.") == ["PII-ACCOUNT"]
    assert pii_rules("The number we have on file for you is 920158817981857.") == ["PII-ACCOUNT"]
    assert pii_rules("Account 9876543210.") == ["PII-ACCOUNT"]          # context, 10 digits
    assert pii_rules("2345 6789 0124") == ["PII-AADHAAR"]               # checksum-valid needs no words


def test_giant_token_is_not_speech():
    assert not is_real_speech(prepare_turn(0, "bot", "reversed text " + "x" * 500))
    assert is_real_speech(prepare_turn(0, "bot", "This call is recorded."))
