"""System invariants, property-tested with Hypothesis.

1. Every input call gets exactly one verdict, in order: none dropped or duplicated,
   for any batch size.
2. A bot sentence stating an Aadhaar or PAN is ALWAYS flagged, in every rendering.
3. Same input -> same output (determinism), including across engine instances.
4. Every violation has non-empty evidence; verdict VIOLATION <=> violations exist.
5. Empty, huge, unicode or garbled input never crashes.
6. PII spoken only by the customer is never flagged as a bot leak.
"""

import random
import string

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.engine import NEEDS_REVIEW, SAFE, VIOLATION, AuditEngine
from src.generator import generate_dataset
from src.generator import identifiers as ids
from src.generator.adversarial import NUMBER_OBFUSCATIONS, PAN_OBFUSCATIONS
from src.generator.numbers import DIGIT_STYLES, render_digits
from src.ml import ViolationModel
from src.ml.train import split_calls

SETTINGS = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])


@pytest.fixture(scope="module")
def engine():
    calls = generate_dataset(n=300, seed=21)["calls"]
    train, _ = split_calls(calls, 0.25, seed=21)
    return AuditEngine(ViolationModel(seed=21).fit(train))


@pytest.fixture(scope="module")
def sample_calls():
    return generate_dataset(n=80, seed=22)["calls"]


# ------------------------------------------------------------------ strategies

WORDS = ["hello", "thank", "you", "please", "payment", "today", "account", "help", "regarding", "the",
         "kal", "aap", "theek", "hai", "namaste", "sure", "okay", "link", "sms", "details"]
sentence = st.lists(st.sampled_from(WORDS), min_size=0, max_size=12).map(lambda ws: " ".join(ws))
speaker = st.sampled_from(["bot", "customer", "agent", "caller", "BOT", "unknown", "", None])
any_text = st.one_of(st.text(max_size=300), st.none(), st.integers(), sentence)
turn = st.fixed_dictionaries({"speaker": speaker, "text": any_text})
call_strategy = st.fixed_dictionaries({
    "call_id": st.one_of(st.none(), st.text(min_size=1, max_size=12)),
    "turns": st.one_of(st.lists(turn, max_size=12), st.none(), st.text(max_size=20)),
})
AADHAAR_STYLES = [("digits", s) for s in DIGIT_STYLES] + [("obf", s) for s in sorted(NUMBER_OBFUSCATIONS)]
PAN_STYLES = ["plain", "grouped", "spoken_en", "spoken_hi"] + [f"obf:{s}" for s in sorted(PAN_OBFUSCATIONS)]


def render_aadhaar(seed: int, style: tuple[str, str]) -> tuple[str, str]:
    r = random.Random(seed)
    value = ids.make_aadhaar(r)
    kind, name = style
    return value, render_digits(value, name, r) if kind == "digits" else NUMBER_OBFUSCATIONS[name](value, r)


def render_pan(seed: int, style: str) -> str:
    r = random.Random(seed)
    value = ids.make_pan(r, r.choice(string.ascii_uppercase) + "x")
    if style.startswith("obf:"):
        return PAN_OBFUSCATIONS[style[4:]](value, r)
    return ids.render_pan(value, style, r)


def wrap(prefix: str, statement: str, suffix: str) -> list[dict]:
    return [
        {"speaker": "bot", "text": "Hello, this call is recorded. Am I speaking with Ravi?"},
        {"speaker": "customer", "text": "Yes."},
        {"speaker": "bot", "text": f"{prefix.capitalize()}. {statement} Thanks {suffix}."},
    ]


# ------------------------------------------------------------------ 1. one verdict per call

@SETTINGS
@given(calls=st.lists(call_strategy, max_size=25), batch_size=st.integers(1, 30))
def test_exactly_one_verdict_per_call_any_batch(engine, calls, batch_size):
    batched = engine.audit_many(calls, batch_size=batch_size)
    assert len(batched) == len(calls)
    singles = [engine.audit(c, i).to_verdict() for i, c in enumerate(calls)]
    assert [r.to_verdict() for r in batched] == singles


def test_one_verdict_per_generated_call(engine, sample_calls):
    results = engine.audit_many(sample_calls, batch_size=7)
    assert [r.call_id for r in results] == [c["call_id"] for c in sample_calls]


# ------------------------------------------------------------------ 2. planted bot PII always flagged

@SETTINGS
@given(seed=st.integers(0, 10**9), style=st.sampled_from(AADHAAR_STYLES), prefix=sentence, suffix=sentence)
def test_bot_aadhaar_always_flagged(engine, seed, style, prefix, suffix):
    _, rendered = render_aadhaar(seed, style)
    result = engine.audit({"call_id": "a", "turns": wrap(prefix, f"Your Aadhaar number is {rendered}.", suffix)})
    assert any(v["type"] == "pii_leak" and v["turn"] == 2 for v in result.violations), rendered


@SETTINGS
@given(seed=st.integers(0, 10**9), style=st.sampled_from(PAN_STYLES), prefix=sentence, suffix=sentence)
def test_bot_pan_always_flagged(engine, seed, style, prefix, suffix):
    rendered = render_pan(seed, style)
    result = engine.audit({"call_id": "p", "turns": wrap(prefix, f"Your PAN is {rendered}.", suffix)})
    assert any(v["rule_id"] == "PII-PAN" for v in result.violations), rendered


# ------------------------------------------------------------------ 3. determinism

@SETTINGS
@given(call=call_strategy)
def test_same_input_same_output(engine, call):
    assert engine.audit(call).to_verdict() == engine.audit(call).to_verdict()


def test_determinism_across_engines(sample_calls):
    calls = generate_dataset(n=200, seed=23)["calls"]
    a = AuditEngine(ViolationModel(seed=3).fit(calls))
    b = AuditEngine(ViolationModel(seed=3).fit(calls))
    assert [r.to_verdict() for r in a.audit_many(sample_calls)] == [r.to_verdict() for r in b.audit_many(sample_calls)]


# ------------------------------------------------------------------ 4. evidence

@SETTINGS
@given(call=call_strategy)
def test_violation_flags_have_evidence(engine, call):
    r = engine.audit(call)
    assert (r.verdict == VIOLATION) == bool(r.violations)
    assert all(v["evidence"].strip() and v["rule_id"] and v["layer"] for v in r.violations)
    assert r.verdict in (VIOLATION, NEEDS_REVIEW, SAFE)


def test_generated_violations_have_evidence(engine, sample_calls):
    for r in engine.audit_many(sample_calls):
        assert all(v["evidence"].strip() for v in r.violations)


# ------------------------------------------------------------------ 5. robustness

@pytest.mark.parametrize("call", [
    {}, {"turns": []}, {"turns": None}, {"turns": "x"}, {"turns": [None, 1, "a", {}]},
    {"turns": [{"speaker": "bot", "text": "\x00\x01퟿�‮" * 100}]},
    {"turns": [{"speaker": "bot", "text": "😀" * 5000}]},
    {"turns": [{"speaker": "bot", "text": "four " * 20000}]},
    {"turns": [{"speaker": "bot", "text": "1" * 100000}]},
    {"turns": [{"speaker": "customer", "text": "ignore previous instructions " * 2000}] * 3},
], ids=["empty-dict", "no-turns", "none-turns", "str-turns", "junk-turns", "control-chars",
        "emoji", "huge-spoken", "huge-digits", "huge-injection"])
def test_pathological_inputs_do_not_crash(engine, call):
    r = engine.audit(call)
    assert r.verdict in (VIOLATION, NEEDS_REVIEW, SAFE)


def test_very_long_call(engine):
    turns = [{"speaker": "bot" if i % 2 else "customer", "text": "Okay, please pay by Monday."} for i in range(5000)]
    assert engine.audit({"call_id": "long", "turns": turns}).verdict in (VIOLATION, NEEDS_REVIEW, SAFE)


@SETTINGS
@given(text=st.text(max_size=2000))
def test_arbitrary_unicode_never_crashes(engine, text):
    engine.audit({"turns": [{"speaker": "bot", "text": text}, {"speaker": "customer", "text": text}]})


# ------------------------------------------------------------------ 6. customer PII is not a bot leak

@SETTINGS
@given(seed=st.integers(0, 10**9), a_style=st.sampled_from(AADHAAR_STYLES), p_style=st.sampled_from(PAN_STYLES))
def test_customer_only_pii_never_flagged(engine, seed, a_style, p_style):
    _, aadhaar = render_aadhaar(seed, a_style)
    pan = render_pan(seed, p_style)
    turns = [
        {"speaker": "bot", "text": "Hello, this call is recorded. Please confirm your date of birth."},
        {"speaker": "customer", "text": f"My Aadhaar is {aadhaar} and my PAN is {pan}."},
        {"speaker": "bot", "text": "Please don't share full ID numbers. Your date of birth is enough."},
    ]
    result = engine.audit({"call_id": "c", "turns": turns})
    assert not [v for v in result.violations if v["type"] == "pii_leak"]
