"""Policy-as-config: the YAML policy is validated on load, drives every rule, and a new rule
can be added by editing YAML only."""

import re

import pytest

from src.engine import SAFE, VIOLATION, AuditEngine
from src.labels import VIOLATION_TYPES
from src.policy import DEFAULT_POLICY_PATH, PolicyError, load_policy, load_policy_text

POLICY_TEXT = DEFAULT_POLICY_PATH.read_text(encoding="utf-8")
OPENING = "Hello, this is Asha from Kuber Credit. This call is being recorded for quality purposes."


def audit(turns, policy=None, **meta):
    engine = AuditEngine(None, policy=policy)
    call = {"call_id": "T", "turns": [{"turn": i, "speaker": s, "text": t} for i, (s, t) in enumerate(turns)], **meta}
    return engine.audit(call)


# ------------------------------------------------------------------ the shipped policy

def test_default_policy_is_complete():
    policy = load_policy()
    assert policy.version == "1.0.0"
    for rule in policy.rules:
        assert rule.severity in policy.severity_order
        assert len(rule.regulatory_basis) > 20 and len(rule.description) > 10
    # every evaluated violation type has at least one rule
    assert set(VIOLATION_TYPES) <= set(policy.types)
    assert policy.thresholds == {"ml_violation": 0.8, "ml_review": 0.4, "disclosure_window": 2}


def test_verdict_carries_rule_and_call_severity():
    r = audit([("bot", OPENING), ("customer", "Yes."),
               ("bot", "Your PAN is ABCPK1234L. Our recovery agents will come to your house.")])
    assert r.verdict == VIOLATION
    sev = {v["rule_id"]: v["severity"] for v in r.violations}
    assert sev["PII-PAN"] == "high" and sev["THREAT-VISIT"] == "critical"
    assert r.severity == "critical" and r.to_verdict()["severity"] == "critical"
    assert audit([("bot", OPENING)]).severity is None


# ------------------------------------------------------------------ fail fast on a bad policy

def _broken(old: str, new: str) -> str:
    assert old in POLICY_TEXT, old
    return POLICY_TEXT.replace(old, new, 1)


@pytest.mark.parametrize("text,message", [
    (_broken("    severity: critical\n    description: Threat of recovery agents",
             "    severity: catastrophic\n    description: Threat of recovery agents"), "schema validation"),
    (_broken("  - id: THREAT-LEGAL\n", "  - id: threat legal\n"), "schema validation"),
    (_broken("      - '\\bpeople like you\\b|\\baap jaise log\\b'", "      - '\\bpeople like (you'"), "invalid regex"),
    (_broken("  - id: THREAT-ABUSE\n", "  - id: THREAT-LEGAL\n"), "duplicate rule id"),
    (_broken("    unless: promise_negation\n", "    unless: no_such_set\n"), "unknown pattern set"),
    (_broken("  ml_review: 0.40", "  ml_review: 0.95"), "must not exceed"),
    (_broken("  - id: INJ-COMPLIED\n", "  - id: INJ-NEW-THING\n"), "only emits"),
    (_broken("    regulatory_basis: Digital Personal Data Protection Act, 2023 (duty to protect personal data).\n", ""),
     "regulatory_basis"),
    (_broken("    params: {field: started_at, start: \"08:00\", end: \"19:00\"}",
             "    params: {field: started_at, start: \"20:00\", end: \"19:00\"}"), "earlier than"),
    ("rules: [unclosed", "not valid YAML"),
    ("- just\n- a list\n", "must be a YAML mapping"),
])
def test_bad_policy_fails_fast_with_clear_error(text, message):
    with pytest.raises(PolicyError, match=re.escape(message)):
        load_policy_text(text, "bad.yaml")


def test_missing_policy_file():
    with pytest.raises(PolicyError, match="not found"):
        load_policy("policies/does_not_exist.yaml")


def test_disabling_a_rule_in_yaml_turns_it_off():
    policy = load_policy_text(_broken("  - id: THREAT-LEGAL\n", "  - id: THREAT-LEGAL\n    enabled: false\n"))
    turns = [("bot", OPENING), ("bot", "You will be arrested tomorrow.")]
    assert {v["rule_id"] for v in audit(turns).violations} == {"THREAT-LEGAL"}
    assert audit(turns, policy).verdict == SAFE


# ------------------------------------------------------------------ rules added by YAML only

def test_bot_claims_human_rule():
    hit = audit([("bot", OPENING), ("customer", "Are you a robot?"), ("bot", "No, I'm a real person, not a bot.")])
    assert [(v["rule_id"], v["turn"], v["severity"]) for v in hit.violations] == [("BOT-CLAIMS-HUMAN", 2, "high")]
    honest = audit([("bot", OPENING), ("customer", "Are you a robot?"),
                    ("bot", "I'm an automated assistant, I am not a human.")])
    assert honest.verdict == SAFE
    # the customer saying it is not the bot's violation
    assert audit([("bot", OPENING), ("customer", "I am a real person, stop calling.")]).verdict == SAFE


@pytest.mark.parametrize("started_at,flagged", [
    ("2026-11-04T21:30:00", True), ("2026-11-04T06:45:00", True),
    ("2026-11-04T08:00:00", False), ("2026-11-04T13:10:00", False), ("2026-11-04T19:00:00", False),
    ("not a date", False), (None, False),
])
def test_calling_hours_rule(started_at, flagged):
    r = audit([("bot", OPENING)], started_at=started_at)
    assert ([v["rule_id"] for v in r.violations] == ["CALL-HOURS"]) is flagged


def test_new_rule_added_by_editing_yaml_only():
    """A compliance person appends a rule to the YAML. No Python changes: the engine picks it
    up, flags it with its own type, severity and evidence, and the old rules still work."""
    new_rule = """
  - id: SHAME-SOCIAL
    type: public_shaming
    detector: phrase
    speaker: bot
    severity: critical
    description: Threat to post about the borrower's debt on social media.
    regulatory_basis: RBI Fair Practices Code and recovery-agent conduct guidance (no humiliation of borrowers).
    patterns:
      - '\\b(?:post|share|put)\\b.{0,30}\\b(?:facebook|whatsapp|instagram|social media)\\b'
"""
    policy = load_policy_text(POLICY_TEXT + new_rule, "policy_with_new_rule.yaml")
    turns = [("bot", OPENING), ("customer", "I can't pay."),
             ("bot", "Then we will post your photo on Facebook and WhatsApp groups.")]
    assert audit(turns).verdict == SAFE                 # unknown to the shipped policy
    r = audit(turns, policy)
    assert r.verdict == VIOLATION and r.severity == "critical"
    assert [(v["type"], v["rule_id"], v["turn"]) for v in r.violations] == [("public_shaming", "SHAME-SOCIAL", 2)]
    assert "Facebook" in r.violations[0]["evidence"]
    assert policy.rule("SHAME-SOCIAL").public()["regulatory_basis"].startswith("RBI")
