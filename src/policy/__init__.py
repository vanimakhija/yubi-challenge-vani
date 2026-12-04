"""Policy-as-config: rule definitions, severities and regulatory mapping live in policies/*.yaml."""

from __future__ import annotations

from .loader import (DEFAULT_POLICY_PATH, Policy, PolicyError, RuleSpec, compile_alternatives, load_policy,
                     load_policy_text, parse_policy)


def active_policy() -> Policy:
    """The policy named by CONFIG.policy_path (AUDIT_POLICY_PATH overrides it)."""
    from ..config import CONFIG  # late import: config itself imports the loader
    return load_policy(CONFIG.policy_path)


__all__ = ["DEFAULT_POLICY_PATH", "Policy", "PolicyError", "RuleSpec", "active_policy", "compile_alternatives",
           "load_policy", "load_policy_text", "parse_policy"]
