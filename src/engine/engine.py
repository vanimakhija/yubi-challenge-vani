"""Verdict engine: combine the rule layer and the ML layer into one verdict per call.

Decision logic (thresholds in src/config.py):
* any rule hit                              -> VIOLATION (rules are high-precision policy)
* ML probability >= ml_violation_threshold  -> VIOLATION
* ml_review_threshold <= p < violation      -> NEEDS_REVIEW (human-in-the-loop band)
* otherwise                                 -> SAFE

Every violation carries the severity of its rule (from the policy file), and the
verdict carries the highest severity among its violations (None when there are none).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..config import CONFIG, Config
from ..ml.model import TypeScore, ViolationModel
from ..policy import Policy, active_policy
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
    severity: str | None = None

    def to_verdict(self) -> dict[str, Any]:
        return {"call_id": self.call_id, "verdict": self.verdict, "severity": self.severity,
                "violations": self.violations, "ml_risk_score": self.ml_risk_score}

    def types(self, layer: str = "combined", threshold: float | None = None) -> set[str]:
        """Predicted violation types for a layer: 'rules', 'ml' or 'combined'."""
        if layer == "rules":
            return {f.type for f in self.rule_flags}
        if layer == "ml":
            thr = CONFIG.ml_violation_threshold if threshold is None else threshold
            return {t for t, s in self.ml_scores.items() if s.probability >= thr}
        return {v["type"] for v in self.violations}


def _violation(flag_type: str, layer: str, rule_id: str, turn: int | None, evidence: str,
               policy: Policy) -> dict[str, Any]:
    return {"type": flag_type, "layer": layer, "rule_id": rule_id, "severity": policy.severity_of(rule_id),
            "turn": turn, "evidence": evidence}


def combine(rule_flags: list[Flag], ml_scores: dict[str, TypeScore], cfg: Config,
            policy: Policy | None = None) -> tuple[str, list[dict[str, Any]]]:
    """Merge rule flags and ML scores into (verdict, violations)."""
    policy = policy or active_policy()
    violations = [_violation(f.type, "rules", f.rule_id, f.turn, f.evidence, policy) for f in rule_flags]
    in_review_band = False
    for vtype, score in ml_scores.items():
        if score.probability >= cfg.ml_violation_threshold:
            same = next((v for v in violations if v["type"] == vtype and v["turn"] == score.turn), None)
            if same is not None:
                same["layer"] = "rules+ml"
            elif score.evidence.strip():
                violations.append(_violation(vtype, "ml", ML_RULE_IDS[vtype], score.turn, score.evidence, policy))
        elif score.probability >= cfg.ml_review_threshold:
            in_review_band = True
    violations.sort(key=lambda v: (v["turn"] if v["turn"] is not None else -1, v["type"]))
    if violations:
        return VIOLATION, violations
    return (NEEDS_REVIEW if in_review_band else SAFE), violations


class AuditEngine:
    """Audits calls. Works rules-only if no model is supplied."""

    def __init__(self, model: ViolationModel | None = None, cfg: Config = CONFIG,
                 policy: Policy | None = None) -> None:
        self.model = model
        self.cfg = cfg
        self.policy = policy or active_policy()

    @classmethod
    def from_artifacts(cls, cfg: Config = CONFIG) -> "AuditEngine":
        model = ViolationModel.load(cfg.model_path) if cfg.model_path.exists() else None
        return cls(model, cfg)

    @staticmethod
    def call_id_of(call: Any, index: int) -> str:
        call = call if isinstance(call, dict) else {}
        return str(call.get("call_id") or f"call-{index}")

    @staticmethod
    def _prepare(call: Any, index: int) -> tuple[str, list, dict[str, Any]]:
        """(call_id, prepared turns, call record). A non-dict call or non-list turns
        is treated as an empty transcript, never an exception."""
        call = call if isinstance(call, dict) else {}
        turns = call.get("turns")
        return AuditEngine.call_id_of(call, index), prepare_call(turns if isinstance(turns, list) else []), call

    def result_from(self, call_id: str, rule_flags: list[Flag], ml_scores: dict[str, TypeScore]) -> AuditResult:
        """Assemble the final result from rule flags and ML scores (shared with streaming)."""
        verdict, violations = combine(rule_flags, ml_scores, self.cfg, self.policy)
        risk = round(max((s.probability for s in ml_scores.values()), default=0.0), 4) if self.model else None
        severity = self.policy.highest_severity([v["severity"] for v in violations])
        return AuditResult(call_id, verdict, violations, risk, rule_flags, ml_scores, severity)

    def _result(self, call_id: str, prepared: list, ml_scores: dict[str, TypeScore],
                meta: dict[str, Any]) -> AuditResult:
        return self.result_from(call_id, run_rules(prepared, self.policy, meta), ml_scores)

    def audit(self, call: Any, index: int = 0) -> AuditResult:
        """Audit one call (the low-latency path)."""
        call_id, prepared, meta = self._prepare(call, index)
        ml_scores = self.model.score_turns(prepared) if (self.model and prepared) else {}
        return self._result(call_id, prepared, ml_scores, meta)

    def audit_many(self, calls: list[Any], batch_size: int = 256) -> list[AuditResult]:
        """Audit many calls; ML scoring is batched for throughput. Output order
        and count always match the input."""
        results: list[AuditResult] = []
        for start in range(0, len(calls), batch_size):
            batch = [self._prepare(c, start + i) for i, c in enumerate(calls[start:start + batch_size])]
            scores: list[dict[str, TypeScore]] = [{} for _ in batch]
            if self.model:
                idx = [k for k, (_, p, _) in enumerate(batch) if p]
                for k, s in zip(idx, self.model.score_many([batch[k][1] for k in idx])):
                    scores[k] = s
            results += [self._result(cid, p, s, m) for (cid, p, m), s in zip(batch, scores)]
        return results
