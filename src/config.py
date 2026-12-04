"""Single source of configuration: thresholds, dataset sizes, seeds and paths.

Run settings live here. Policy settings (ML thresholds, disclosure window, every rule)
live in the policy file, policies/policy_v1.yaml; load_config() copies the policy's
thresholds into Config so the rest of the code reads one object. Any field can be
overridden with an environment variable named AUDIT_<FIELD>
(e.g. AUDIT_ML_VIOLATION_THRESHOLD=0.9, AUDIT_POLICY_PATH=policies/other.yaml).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

from .policy.loader import DEFAULT_POLICY_PATH, load_policy

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Config:
    # ---- policy ----------------------------------------------------------------
    policy_path: Path = DEFAULT_POLICY_PATH
    # Defaults below mirror policy_v1.yaml; load_config() takes the real values from the policy.
    ml_violation_threshold: float = 0.80   # p >= this -> VIOLATION
    ml_review_threshold: float = 0.40      # review <= p < violation -> NEEDS_REVIEW
    disclosure_window: int = 2             # disclosure must come within the first N bot turns
    robust_normalization: bool = True      # ASR fillers removed + fuzzy policy keywords (src/preprocess)

    # ---- data ----------------------------------------------------------------
    seed: int = 42                         # in-distribution data, split and model seed
    dev_ood_seed: int = 2027               # dev out-of-sample set (2nd template bank)
    blind_seed: int = 2028                 # blind out-of-sample set (3rd template bank)
    adversarial_seed: int = 7
    n_calls: int = 2000
    n_dev_ood_calls: int = 1000
    n_blind_calls: int = 1000
    n_adversarial_calls: int = 300
    test_fraction: float = 0.25            # in-distribution held-out share
    dev_ood_val_fraction: float = 0.5      # dev-OOD share kept for validation (rest is training)

    n_noise_calls: int = 1000              # blind-set calls used for the ASR-noise sweep
    noise_levels: str = "0,0.05,0.10,0.20" # word error rates for the sweep
    noise_seed: int = 99

    # ---- benchmark -----------------------------------------------------------
    benchmark_calls: int = 1000
    benchmark_workers: int = 0             # 0 -> os.cpu_count()
    daily_volume: int = 100_000

    # ---- paths ---------------------------------------------------------------
    data_dir: Path = ROOT / "data"
    artifacts_dir: Path = ROOT / "artifacts"
    reports_dir: Path = ROOT / "reports"

    @property
    def model_path(self) -> Path:
        return self.artifacts_dir / "ml_model.joblib"

    @property
    def in_dist_path(self) -> Path:
        return self.data_dir / "transcripts.json"

    @property
    def dev_ood_path(self) -> Path:
        return self.data_dir / "ood_dev.json"

    @property
    def blind_path(self) -> Path:
        return self.data_dir / "ood_blind.json"

    @property
    def adversarial_path(self) -> Path:
        return self.data_dir / "adversarial.json"


POLICY_FIELDS = {"ml_violation_threshold": "ml_violation", "ml_review_threshold": "ml_review",
                 "disclosure_window": "disclosure_window"}


def _parse(raw: str, default: object) -> object:
    if isinstance(default, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return Path(raw) if isinstance(default, Path) else type(default)(raw)


def load_config() -> Config:
    """Build a Config: policy thresholds first, then AUDIT_* environment overrides."""
    overrides = {}
    for f in fields(Config):
        raw = os.environ.get(f"AUDIT_{f.name.upper()}")
        if raw is not None:
            overrides[f.name] = _parse(raw, getattr(Config, f.name))
    policy_path = overrides.get("policy_path", DEFAULT_POLICY_PATH)
    if not Path(policy_path).is_absolute():
        policy_path = ROOT / policy_path
    overrides["policy_path"] = Path(policy_path)
    policy = load_policy(overrides["policy_path"])  # validates; raises PolicyError on a bad file
    for cfg_name, policy_name in POLICY_FIELDS.items():
        overrides.setdefault(cfg_name, policy.thresholds[policy_name])
    cfg = Config(**overrides)
    if not 0 <= cfg.ml_review_threshold <= cfg.ml_violation_threshold <= 1:
        raise ValueError("need 0 <= ml_review_threshold <= ml_violation_threshold <= 1")
    return cfg


def noise_levels(cfg: "Config") -> list[float]:
    return [float(x) for x in cfg.noise_levels.split(",") if x.strip()]


CONFIG = load_config()
