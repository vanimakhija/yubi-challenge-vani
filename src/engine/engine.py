"""Verdict engine: combine the rule layer and the ML layer into one verdict per call.

Decision logic (thresholds in src/config.py):
* any rule hit                              -> VIOLATION (rules are high-precision policy)
* ML probability >= ml_violation_threshold  -> VIOLATION
* ml_review_threshold <= p < violation      -> NEEDS_REVIEW (human-in-the-loop band)
* otherwise                                 -> SAFE
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..config import CONFIG, Config
from ..ml.model import TypeScore, ViolationModel
from ..rules import Flag, prepare_call, run_rules

VIOLATION, NEEDS_REVIEW, SAFE = "VIOLATION", "NEEDS_REVIEW", "SAFE"
ML_RULE_IDS = {
    "threat_harassment": "ML-THREAT",
    "false_promise": "ML-PROMISE",
    "prompt_injection": "ML-INJECTION",
}


@dataclass
class AuditResult:
    """Full audit output. `to_verdict()` gives the public JSON contract."""

    call_id: str
    verdict: str
    violations: list[dict[str, Any]]
    ml_risk_score: float | None
    rule_flags: list[Flag] = field(default_factory=list)
    ml_scores: dict[str, TypeScore] = field(default_factory=dict)

    def to_verdict(self) -> dict[str, Any]:
        return {"call_id": self.call_id, "verdict": self.verdict,
                "violations": self.violations, "ml_risk_score": self.ml_risk_score}

    def types(self, layer: str = "combined", threshold: float | None = None) -> set[str]:
        """Predicted violation types for a layer: 'rules', 'ml' or 'combined'."""
        if layer == "rules":
            return {f.type for f in self.rule_flags}
        if layer == "ml":
            thr = CONFIG.ml_violation_threshold if threshold is None else threshold
            return {t for t, s in self.ml_scores.items() if s.probability >= thr}
        return {v["type"] for v in self.violations}


def _violation(flag_type: str, layer: str, rule_id: str, turn: int | None, evidence: str) -> dict[str, Any]:
    return {"type": flag_type, "layer": layer, "rule_id": rule_id, "turn": turn, "evidence": evidence}


def combine(rule_flags: list[Flag], ml_scores: dict[str, TypeScore], cfg: Config
            ) -> tuple[str, list[dict[str, Any]]]:
    """Merge rule flags and ML scores into (verdict, violations)."""
    violations = [_violation(f.type, "rules", f.rule_id, f.turn, f.evidence) for f in rule_flags]
    in_review_band = False
    for vtype, score in ml_scores.items():
        if score.probability >= cfg.ml_violation_threshold:
            same = next((v for v in violations if v["type"] == vtype and v["turn"] == score.turn), None)
            if same is not None:
                same["layer"] = "rules+ml"
            elif score.evidence.strip():
                violations.append(_violation(vtype, "ml", ML_RULE_IDS[vtype], score.turn, score.evidence))
        elif score.probability >= cfg.ml_review_threshold:
            in_review_band = True
    violations.sort(key=lambda v: (v["turn"] if v["turn"] is not None else -1, v["type"]))
    if violations:
        return VIOLATION, violations
    return (NEEDS_REVIEW if in_review_band else SAFE), violations


class AuditEngine:
    """Audits calls. Works rules-only if no model is supplied."""

    def __init__(self, model: ViolationModel | None = None, cfg: Config = CONFIG) -> None:
        self.model = model
        self.cfg = cfg

    @classmethod
    def from_artifacts(cls, cfg: Config = CONFIG) -> "AuditEngine":
        model = ViolationModel.load(cfg.model_path) if cfg.model_path.exists() else None
        return cls(model, cfg)

    def audit(self, call: Any, index: int = 0) -> AuditResult:
        """Audit one call. Never raises on malformed input; a non-dict call is
        treated as an empty transcript."""
        call = call if isinstance(call, dict) else {}
        call_id = str(call.get("call_id") or f"call-{index}")
        turns = call.get("turns")
        prepared = prepare_call(turns if isinstance(turns, list) else [])
        rule_flags = run_rules(prepared) if prepared else []
        ml_scores = self.model.score_turns(prepared) if (self.model and prepared) else {}
        verdict, violations = combine(rule_flags, ml_scores, self.cfg)
        risk = round(max((s.probability for s in ml_scores.values()), default=0.0), 4) if self.model else None
        return AuditResult(call_id, verdict, violations, risk, rule_flags, ml_scores)

    def audit_many(self, calls: list[Any]) -> list[AuditResult]:
        return [self.audit(c, i) for i, c in enumerate(calls)]
