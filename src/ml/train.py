"""Train/validation splits and model training. Run: python -m src.ml.train

Data protocol (see DECISIONS.md):
* in-distribution set (default templates) -> train / test split
* dev OOD set (2nd template bank)         -> train / validation split
* blind OOD set (3rd template bank)       -> never touched here
"""

from __future__ import annotations

import json
import random
from typing import Any

from ..config import CONFIG, Config
from ..labels import load_calls
from .model import ViolationModel

Calls = list[dict[str, Any]]


def split_calls(calls: Calls, test_fraction: float, seed: int) -> tuple[Calls, Calls]:
    """Deterministic call-level split, stratified by clean/violation, so no
    call's sentences leak between the two sides."""
    rng = random.Random(seed)
    train, test = [], []
    for is_clean in (True, False):
        group = sorted((c for c in calls if c["labels"]["is_clean"] == is_clean), key=lambda c: c["call_id"])
        rng.shuffle(group)
        cut = round(len(group) * test_fraction)
        test += group[:cut]
        train += group[cut:]
    return sorted(train, key=_call_id), sorted(test, key=_call_id)


def _call_id(call: dict[str, Any]) -> str:
    return call["call_id"]


def load_splits(cfg: Config = CONFIG) -> dict[str, Calls]:
    """All evaluation splits, rebuilt deterministically from the data files."""
    in_train, in_test = split_calls(load_calls(cfg.in_dist_path), cfg.test_fraction, cfg.seed)
    dev_train, dev_val = split_calls(load_calls(cfg.dev_ood_path), cfg.dev_ood_val_fraction, cfg.seed)
    return {"in_train": in_train, "in_test": in_test, "dev_train": dev_train, "dev_val": dev_val}


def train_model(cfg: Config = CONFIG) -> tuple[ViolationModel, dict[str, Calls]]:
    splits = load_splits(cfg)
    model = ViolationModel(seed=cfg.seed).fit(splits["in_train"] + splits["dev_train"])
    model.save(cfg.model_path)
    manifest = {name: [c["call_id"] for c in calls] for name, calls in splits.items()}
    (cfg.artifacts_dir / "split.json").write_text(json.dumps(manifest), encoding="utf-8")
    return model, splits


if __name__ == "__main__":
    m, s = train_model()
    print(f"trained on {len(s['in_train']) + len(s['dev_train'])} calls; saved {CONFIG.model_path}")
    print(json.dumps(m.train_stats, indent=2))
