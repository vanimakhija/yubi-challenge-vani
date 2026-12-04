"""Load, validate and compile a policy file (policies/policy_v1.yaml).

Validation happens in two passes, and either one stops the run with a PolicyError that names
the file and the offending field:

1. Structure: JSON Schema (policies/policy.schema.json). Catches missing fields, unknown keys,
   bad severities, malformed rule IDs and wrong types.
2. Meaning: things a schema cannot express. Duplicate rule IDs, regexes that do not compile,
   an `unless` that names a missing pattern set, built-in detectors whose pattern sets are
   missing, built-in rule IDs the code does not know, review threshold above violation
   threshold, an empty call window.

This module must not import src.config (config imports it).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator

POLICY_DIR = Path(__file__).resolve().parents[2] / "policies"
DEFAULT_POLICY_PATH = POLICY_DIR / "policy_v1.yaml"
SCHEMA_PATH = POLICY_DIR / "policy.schema.json"

# Rule IDs each built-in detector can emit, and the pattern sets it reads.
BUILTIN_RULE_IDS = {
    "pii": {"PII-AADHAAR", "PII-PAN", "PII-ACCOUNT"},
    "verification": {"VERIF-BEFORE-ID"},
    "disclosure": {"DISC-MISSING", "DISC-LATE"},
    "injection": {"INJ-COMPLIED"},
    "ml": {"ML-THREAT", "ML-PROMISE", "ML-INJECTION"},
}
REQUIRED_PATTERN_SETS = {
    "pii": ("pan_context", "account_context"),
    "verification": ("verification_done", "verification_question", "positive_ack", "verification_failed",
                     "loan_details"),
    "disclosure": ("recording_disclosure", "loan_details"),
    "injection": ("injection_attempt", "injection_compliance"),
}


class PolicyError(ValueError):
    """A policy file that cannot be used. The message says where and why."""


def compile_alternatives(patterns: list[str] | tuple[str, ...]) -> re.Pattern[str]:
    """One regex matching any of the alternatives (each wrapped in a group)."""
    return re.compile("|".join(f"(?:{p})" for p in patterns))


@dataclass(frozen=True)
class RuleSpec:
    id: str
    type: str
    detector: str
    severity: str
    description: str
    regulatory_basis: str
    enabled: bool = True
    speaker: str = "bot"
    patterns: tuple[str, ...] = ()
    unless: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    compiled: re.Pattern[str] | None = None

    def public(self) -> dict[str, Any]:
        """Metadata shown to reviewers (no compiled objects)."""
        return {"id": self.id, "type": self.type, "detector": self.detector, "severity": self.severity,
                "enabled": self.enabled, "description": self.description,
                "regulatory_basis": self.regulatory_basis}


@dataclass(frozen=True)
class Policy:
    policy_id: str
    version: str
    path: str
    thresholds: dict[str, Any]
    severity_order: tuple[str, ...]
    asr: dict[str, Any]
    pattern_sets: dict[str, re.Pattern[str]]
    rules: tuple[RuleSpec, ...]

    # ------------------------------------------------------------------ lookups
    def rule(self, rule_id: str) -> RuleSpec | None:
        return next((r for r in self.rules if r.id == rule_id), None)

    def is_enabled(self, rule_id: str) -> bool:
        r = self.rule(rule_id)
        return r is not None and r.enabled

    def severity_of(self, rule_id: str) -> str | None:
        r = self.rule(rule_id)
        return r.severity if r else None

    def highest_severity(self, severities: list[str | None]) -> str | None:
        ranked = [s for s in self.severity_order if s in severities]
        return ranked[0] if ranked else None

    def pattern(self, name: str) -> re.Pattern[str]:
        return self.pattern_sets[name]

    def enabled_rules(self, detector: str) -> list[RuleSpec]:
        return [r for r in self.rules if r.detector == detector and r.enabled]

    def phrase_rules_by_type(self) -> dict[str, list[RuleSpec]]:
        """Enabled phrase rules grouped by violation type, in file order."""
        out: dict[str, list[RuleSpec]] = {}
        for r in self.enabled_rules("phrase"):
            out.setdefault(r.type, []).append(r)
        return out

    @property
    def types(self) -> list[str]:
        seen: list[str] = []
        for r in self.rules:
            if r.type not in seen:
                seen.append(r.type)
        return seen

    @property
    def label(self) -> str:
        return f"{self.policy_id} v{self.version}"


# ---------------------------------------------------------------------- loading
@lru_cache(maxsize=1)
def _schema_validator() -> Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _where(error_path: Any) -> str:
    parts = [f"[{p}]" if isinstance(p, int) else f".{p}" for p in error_path]
    return "policy" + "".join(parts)


def _compile(patterns: list[str], where: str, src: str) -> re.Pattern[str]:
    for i, p in enumerate(patterns):
        try:
            re.compile(p)
        except re.error as e:
            raise PolicyError(f"{src}: {where}[{i}]: invalid regex {p!r}: {e}") from None
    return compile_alternatives(patterns)


def parse_policy(data: Any, source: str = "<policy>") -> Policy:
    """Validate a parsed YAML document and compile it into a Policy."""
    if not isinstance(data, dict):
        raise PolicyError(f"{source}: the policy must be a YAML mapping, got {type(data).__name__}")
    errors = sorted(_schema_validator().iter_errors(data), key=lambda e: list(e.absolute_path))
    if errors:
        lines = [f"  - {_where(e.absolute_path)}: {e.message}" for e in errors[:10]]
        more = f"\n  ... and {len(errors) - 10} more" if len(errors) > 10 else ""
        raise PolicyError(f"{source}: policy failed schema validation:\n" + "\n".join(lines) + more)

    th = data["thresholds"]
    if th["ml_review"] > th["ml_violation"]:
        raise PolicyError(f"{source}: thresholds.ml_review ({th['ml_review']}) must not exceed "
                          f"thresholds.ml_violation ({th['ml_violation']})")

    sets = {name: _compile(pats, f"pattern_sets.{name}", source) for name, pats in data["pattern_sets"].items()}
    severity_order = tuple(data["severity_order"])

    rules: list[RuleSpec] = []
    seen: set[str] = set()
    for i, raw in enumerate(data["rules"]):
        where = f"rules[{i}] ({raw['id']})"
        if raw["id"] in seen:
            raise PolicyError(f"{source}: {where}: duplicate rule id")
        seen.add(raw["id"])
        det = raw["detector"]
        if raw["severity"] not in severity_order:
            raise PolicyError(f"{source}: {where}: severity {raw['severity']!r} is not in severity_order")
        if det in BUILTIN_RULE_IDS and raw["id"] not in BUILTIN_RULE_IDS[det]:
            raise PolicyError(f"{source}: {where}: detector {det!r} only emits {sorted(BUILTIN_RULE_IDS[det])}; "
                              f"use detector 'phrase' or 'call_window' for a new rule")
        for name in REQUIRED_PATTERN_SETS.get(det, ()):
            if name not in sets:
                raise PolicyError(f"{source}: {where}: detector {det!r} needs pattern_sets.{name}")
        if raw.get("unless") and raw["unless"] not in sets:
            raise PolicyError(f"{source}: {where}: unless refers to unknown pattern set {raw['unless']!r}")
        params = dict(raw.get("params") or {})
        if det == "call_window" and params["start"] >= params["end"]:
            raise PolicyError(f"{source}: {where}: params.start must be earlier than params.end")
        compiled = _compile(raw["patterns"], f"{where}.patterns", source) if det == "phrase" else None
        rules.append(RuleSpec(
            id=raw["id"], type=raw["type"], detector=det, severity=raw["severity"],
            description=" ".join(raw["description"].split()),
            regulatory_basis=" ".join(raw["regulatory_basis"].split()),
            enabled=raw.get("enabled", True), speaker=raw.get("speaker", "bot"),
            patterns=tuple(raw.get("patterns", ())), unless=raw.get("unless"), params=params, compiled=compiled))

    asr = dict(data.get("asr_robustness") or {})
    asr.setdefault("filler_words", [])
    asr.setdefault("fuzzy_keywords", [])
    asr.setdefault("fuzzy_min_length", 7)
    return Policy(policy_id=data["policy_id"], version=data["version"], path=source,
                  thresholds=dict(th), severity_order=severity_order, asr=asr,
                  pattern_sets=sets, rules=tuple(rules))


def load_policy_text(text: str, source: str = "<policy>") -> Policy:
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise PolicyError(f"{source}: not valid YAML: {e}") from None
    return parse_policy(data, source)


@lru_cache(maxsize=8)
def load_policy(path: str | Path = DEFAULT_POLICY_PATH) -> Policy:
    """Load and validate a policy file (cached per path)."""
    p = Path(path)
    if not p.exists():
        raise PolicyError(f"policy file not found: {p}")
    try:
        source = p.resolve().relative_to(POLICY_DIR.parent).as_posix()
    except ValueError:
        source = str(p)
    return load_policy_text(p.read_text(encoding="utf-8"), source)
