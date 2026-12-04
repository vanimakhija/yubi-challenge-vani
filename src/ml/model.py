"""Layer 2: TF-IDF (word + char n-grams) + logistic regression, one per fuzzy type.

Why this model: the workload is short, noisy, code-mixed text where paraphrase
matters more than syntax. Character n-grams absorb Hinglish spelling variation
("pakka"/"pakkaa") and ASR noise. Word n-grams capture phrases ("recovery agent").
A linear model trains in seconds on a CPU, scores in microseconds, gives
probabilities we can threshold and calibrate, and its weights are inspectable,
which matters for an audit tool.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from ..labels import ML_TYPES
from ..rules.base import PreparedTurn, prepare_call
from .features import Instance, instance_labels, instances_for

MODEL_VERSION = "1.0"


def build_pipeline(seed: int) -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                 token_pattern=r"(?u)\b\w[\w']*\b")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True,
                                 max_features=60_000)),
    ])
    clf = LogisticRegression(C=4.0, max_iter=2000, random_state=seed)
    return Pipeline([("features", features), ("clf", clf)])


@dataclass
class TypeScore:
    probability: float
    turn: int | None
    evidence: str


class ViolationModel:
    """One binary classifier per ML-covered violation type."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.pipelines: dict[str, Pipeline] = {}
        self.train_stats: dict[str, dict[str, int]] = {}

    # ------------------------------------------------------------------ training
    def fit(self, calls: list[dict[str, Any]]) -> "ViolationModel":
        prepared = [prepare_call(c.get("turns")) for c in calls]
        for vtype in ML_TYPES:
            texts: list[str] = []
            labels: list[int] = []
            for call, turns in zip(calls, prepared):
                texts += [i.text for i in instances_for(vtype, turns)]
                labels += instance_labels(vtype, call, turns)
            if len(set(labels)) < 2:
                raise ValueError(f"training data for {vtype} has a single class")
            self.pipelines[vtype] = build_pipeline(self.seed).fit(texts, labels)
            self.train_stats[vtype] = {"instances": len(labels), "positives": int(sum(labels))}
        return self

    # ------------------------------------------------------------------ inference
    def score_turns(self, turns: list[PreparedTurn]) -> dict[str, TypeScore]:
        """Highest-probability instance per type for one call."""
        scores: dict[str, TypeScore] = {}
        for vtype, pipe in self.pipelines.items():
            instances: list[Instance] = instances_for(vtype, turns)
            if not instances:
                scores[vtype] = TypeScore(0.0, None, "")
                continue
            probs = pipe.predict_proba([i.text for i in instances])[:, 1]
            best = int(np.argmax(probs))
            scores[vtype] = TypeScore(float(probs[best]), instances[best].turn, instances[best].evidence)
        return scores

    # ------------------------------------------------------------------ persistence
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"version": MODEL_VERSION, "seed": self.seed, "pipelines": self.pipelines,
                     "train_stats": self.train_stats}, path)

    @classmethod
    def load(cls, path: Path) -> "ViolationModel":
        blob = joblib.load(path)
        model = cls(seed=blob["seed"])
        model.pipelines = blob["pipelines"]
        model.train_stats = blob["train_stats"]
        return model
