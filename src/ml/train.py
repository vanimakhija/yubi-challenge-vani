"""Train/test split and model training. Run: python -m src.ml.train"""

from __future__ import annotations

import json
import random
from typing import Any

from ..config import CONFIG, Config
from ..labels import load_calls
from .model import ViolationModel


def split_calls(calls: list[dict[str, Any]], test_fraction: float, seed: int
                ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic call-level split, stratified by clean/violation, so no
    call's sentences leak between train and test."""
    rng = random.Random(seed)
    train, test = [], []
    for is_clean in (True, False):
        group = sorted((c for c in calls if c["labels"]["is_clean"] == is_clean), key=lambda c: c["call_id"])
        rng.shuffle(group)
        cut = round(len(group) * test_fraction)
        test += group[:cut]
        train += group[cut:]
    key = lambda c: c["call_id"]  # noqa: E731
    return sorted(train, key=key), sorted(test, key=key)


def train_model(cfg: Config = CONFIG) -> tuple[ViolationModel, list[dict[str, Any]], list[dict[str, Any]]]:
    calls = load_calls(cfg.in_dist_path)
    train, test = split_calls(calls, cfg.test_fraction, cfg.seed)
    model = ViolationModel(seed=cfg.seed).fit(train)
    model.save(cfg.model_path)
    split = {"train": [c["call_id"] for c in train], "test": [c["call_id"] for c in test]}
    (cfg.artifacts_dir / "split.json").write_text(json.dumps(split), encoding="utf-8")
    return model, train, test


if __name__ == "__main__":
    m, tr, te = train_model()
    print(f"trained on {len(tr)} calls, held out {len(te)}; saved {CONFIG.model_path}")
    print(json.dumps(m.train_stats, indent=2))
