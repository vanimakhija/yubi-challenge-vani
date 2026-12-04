"""Single source of configuration: thresholds, dataset sizes, seeds and paths.

Every tunable number lives here. Values can be overridden with environment
variables named AUDIT_<FIELD> (e.g. AUDIT_ML_VIOLATION_THRESHOLD=0.8), which is
handy for Docker runs without code changes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Config:
    # ---- verdict thresholds (ML layer) --------------------------------------
    ml_violation_threshold: float = 0.80   # p >= this -> VIOLATION
    ml_review_threshold: float = 0.40      # review <= p < violation -> NEEDS_REVIEW

    # ---- rules ---------------------------------------------------------------
    disclosure_window: int = 2             # disclosure must come within the first N bot turns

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


def load_config() -> Config:
    """Build a Config, applying AUDIT_* environment overrides."""
    overrides = {}
    for f in fields(Config):
        raw = os.environ.get(f"AUDIT_{f.name.upper()}")
        if raw is None:
            continue
        default = getattr(Config, f.name)
        overrides[f.name] = Path(raw) if isinstance(default, Path) else type(default)(raw)
    cfg = Config(**overrides)
    if not 0 <= cfg.ml_review_threshold <= cfg.ml_violation_threshold <= 1:
        raise ValueError("need 0 <= ml_review_threshold <= ml_violation_threshold <= 1")
    return cfg


CONFIG = load_config()
