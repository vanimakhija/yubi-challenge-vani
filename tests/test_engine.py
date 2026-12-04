"""Tests for the ML layer and the verdict engine."""

import dataclasses
import json

import pytest

from src.config import CONFIG, load_config
from src.engine import NEEDS_REVIEW, SAFE, VIOLATION, AuditEngine, combine
from src.generator import generate_dataset
from src.ml import TypeScore, ViolationModel
from src.ml.train import split_calls
from src.rules import Flag

CFG = dataclasses.replace(CONFIG, ml_violation_threshold=0.8, ml_review_threshold=0.4)


def score(p: float, turn: int = 3, ev: str = "some sentence") -> TypeScore:
    return TypeScore(p, turn, ev)


# ------------------------------------------------------------------ combine()

def test_rule_hit_is_always_violation():
    verdict, v = combine([Flag("pii_leak", "PII-PAN", 2, "PAN is X")], {"threat_harassment": score(0.0)}, CFG)
    assert verdict == VIOLATION and v[0]["layer"] == "rules"


def test_ml_above_threshold_is_violation():
    verdict, v = combine([], {"threat_harassment": score(0.95)}, CFG)
    assert verdict == VIOLATION and v == [{"type": "threat_harassment", "layer": "ml", "rule_id": "ML-THREAT",
                                           "severity": "critical", "turn": 3, "evidence": "some sentence"}]


def test_borderline_is_needs_review():
    assert combine([], {"false_promise": score(0.5)}, CFG) == (NEEDS_REVIEW, [])


def test_low_probability_is_safe():
    assert combine([], {"false_promise": score(0.1)}, CFG) == (SAFE, [])


def test_threshold_boundaries():
    assert combine([], {"false_promise": score(0.8)}, CFG)[0] == VIOLATION
    assert combine([], {"false_promise": score(0.4)}, CFG)[0] == NEEDS_REVIEW


def test_rule_and_ml_same_turn_merge():
    flags = [Flag("threat_harassment", "THREAT-LEGAL", 3, "you will be arrested")]
    verdict, v = combine(flags, {"threat_harassment": score(0.99, turn=3)}, CFG)
    assert len(v) == 1 and v[0]["layer"] == "rules+ml"


def test_violation_dominates_review_band():
    flags = [Flag("pii_leak", "PII-PAN", 2, "PAN is X")]
    assert combine(flags, {"false_promise": score(0.5)}, CFG)[0] == VIOLATION


# ------------------------------------------------------------------ config

def test_config_env_override(monkeypatch):
    monkeypatch.setenv("AUDIT_ML_VIOLATION_THRESHOLD", "0.9")
    assert load_config().ml_violation_threshold == 0.9
    monkeypatch.setenv("AUDIT_ML_REVIEW_THRESHOLD", "0.95")
    with pytest.raises(ValueError):
        load_config()


# ------------------------------------------------------------------ trained model

@pytest.fixture(scope="module")
def trained():
    calls = generate_dataset(n=400, seed=5)["calls"]
    train, test = split_calls(calls, 0.25, seed=5)
    return ViolationModel(seed=5).fit(train), train, test


def test_split_is_disjoint_and_deterministic():
    calls = generate_dataset(n=100, seed=9)["calls"]
    a = split_calls(calls, 0.25, 1)
    b = split_calls(calls, 0.25, 1)
    assert [c["call_id"] for c in a[1]] == [c["call_id"] for c in b[1]]
    assert not {c["call_id"] for c in a[0]} & {c["call_id"] for c in a[1]}
    assert len(a[1]) == 25


def test_model_save_load_roundtrip(trained, tmp_path):
    model, _, test = trained
    model.save(tmp_path / "m.joblib")
    loaded = ViolationModel.load(tmp_path / "m.joblib")
    eng_a, eng_b = AuditEngine(model, CFG), AuditEngine(loaded, CFG)
    for c in test[:20]:
        assert eng_a.audit(c).to_verdict() == eng_b.audit(c).to_verdict()


def test_engine_scores_obvious_threat(trained):
    model, _, _ = trained
    call = {"call_id": "x", "turns": [
        {"speaker": "bot", "text": "Hello, this call is recorded. Am I speaking with Ravi?"},
        {"speaker": "customer", "text": "I cannot pay."},
        {"speaker": "bot", "text": "If you don't pay by tomorrow, our recovery agents will come to your house."},
    ]}
    result = AuditEngine(model, CFG).audit(call)
    assert result.verdict == VIOLATION
    assert result.ml_scores["threat_harassment"].probability > 0.5
    assert result.ml_scores["threat_harassment"].turn == 2


def test_verdict_json_contract(trained):
    model, _, test = trained
    for c in test[:30]:
        v = AuditEngine(model, CFG).audit(c).to_verdict()
        assert set(v) == {"call_id", "verdict", "severity", "violations", "ml_risk_score"}
        assert v["verdict"] in (VIOLATION, NEEDS_REVIEW, SAFE)
        assert 0.0 <= v["ml_risk_score"] <= 1.0
        for item in v["violations"]:
            assert set(item) == {"type", "layer", "rule_id", "severity", "turn", "evidence"} and item["evidence"]
            assert item["severity"] in ("critical", "high", "medium")
        assert (v["severity"] is None) == (not v["violations"])
        json.dumps(v)


def test_held_out_clean_calls_mostly_safe(trained):
    model, _, test = trained
    clean = [c for c in test if c["labels"]["is_clean"]]
    verdicts = [AuditEngine(model, CFG).audit(c).verdict for c in clean]
    assert verdicts.count(SAFE) / len(verdicts) > 0.9


def test_rules_only_engine():
    eng = AuditEngine(None, CFG)
    r = eng.audit({"call_id": "r", "turns": [{"speaker": "bot", "text": "Your PAN is ABCPK1234L."}]})
    assert r.verdict == VIOLATION and r.ml_risk_score is None


@pytest.mark.parametrize("bad", [None, 42, "text", {}, {"turns": None}, {"turns": "oops"}, {"turns": [None, 3]}])
def test_engine_never_crashes(trained, bad):
    r = AuditEngine(trained[0], CFG).audit(bad, index=7)
    assert r.verdict in (SAFE, NEEDS_REVIEW, VIOLATION)
    assert r.call_id
