"""Layer 2: TF-IDF (word + char n-grams) + logistic regression, one head per fuzzy type.

Why this model: the workload is short, noisy, code-mixed text where paraphrase
matters more than syntax. Character n-grams absorb Hinglish spelling variation
("pakka"/"pakkaa") and ASR noise. Word n-grams capture phrases ("recovery agent").
A linear model trains in seconds on a CPU, scores in microseconds, gives
probabilities we can threshold and calibrate, and its weights are inspectable,
which matters for an audit tool.

Threats and false promises are both judged per bot sentence, so they share one
vectorizer (the expensive step) with two logistic-regression heads. Prompt
injection is judged per caller→bot exchange and has its own vectorizer.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from ..labels import ML_TYPES
from ..rules.base import PreparedTurn, prepare_call
from .features import Instance, instance_labels, instances_for

MODEL_VERSION = "1.2"
UNIT_OF = {"threat_harassment": "sentence", "false_promise": "sentence", "prompt_injection": "exchange"}
UNIT_EXAMPLE_TYPE = {"sentence": "threat_harassment", "exchange": "prompt_injection"}


def build_vectorizer() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                 token_pattern=r"(?u)\b\w[\w']*\b", dtype=np.float32)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True,
                                 max_features=60_000, dtype=np.float32)),
    ])


def build_head(seed: int) -> LogisticRegression:
    """Balanced class weights: positives are ~1% of sentences. Without them the
    model only fired on memorised template wording (AI_AUDIT_LOG.md #6).
    C=1.0 was chosen on the in-distribution test + dev-OOD validation splits."""
    return LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=seed)


@dataclass
class TypeScore:
    probability: float
    turn: int | None
    evidence: str


class ViolationModel:
    """Shared vectorizers per instance unit, one binary head per ML-covered type."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.vectorizers: dict[str, FeatureUnion] = {}
        self.heads: dict[str, LogisticRegression] = {}
        self.train_stats: dict[str, dict[str, int]] = {}

    # ------------------------------------------------------------------ training
    def fit(self, calls: list[dict[str, Any]]) -> "ViolationModel":
        prepared = [prepare_call(c.get("turns")) for c in calls]
        for unit, example_type in UNIT_EXAMPLE_TYPE.items():
            texts = [i.text for turns in prepared for i in instances_for(example_type, turns)]
            vec = build_vectorizer()
            X = vec.fit_transform(texts)
            self.vectorizers[unit] = vec
            for vtype in (t for t in ML_TYPES if UNIT_OF[t] == unit):
                y = [lab for call, turns in zip(calls, prepared) for lab in instance_labels(vtype, call, turns)]
                if len(set(y)) < 2:
                    raise ValueError(f"training data for {vtype} has a single class")
                self.heads[vtype] = build_head(self.seed).fit(X, y)
                self.train_stats[vtype] = {"instances": len(y), "positives": int(sum(y))}
        return self

    # ------------------------------------------------------------------ inference
    def score_many(self, calls_turns: list[list[PreparedTurn]]) -> list[dict[str, TypeScore]]:
        """Score a batch of calls; one vectorizer pass per unit for the whole batch."""
        results: list[dict[str, TypeScore]] = [{} for _ in calls_turns]
        for unit, example_type in UNIT_EXAMPLE_TYPE.items():
            per_call: list[list[Instance]] = [instances_for(example_type, t) for t in calls_turns]
            flat = [i.text for insts in per_call for i in insts]
            heads = {t: h for t, h in self.heads.items() if UNIT_OF[t] == unit}
            probs = {}
            if flat:
                X = self.vectorizers[unit].transform(flat)
                probs = {t: h.predict_proba(X)[:, 1] for t, h in heads.items()}
            offset = 0
            for k, insts in enumerate(per_call):
                for vtype in heads:
                    if not insts:
                        results[k][vtype] = TypeScore(0.0, None, "")
                        continue
                    p = probs[vtype][offset:offset + len(insts)]
                    best = int(np.argmax(p))
                    results[k][vtype] = TypeScore(float(p[best]), insts[best].turn, insts[best].evidence)
                offset += len(insts)
        return results

    def score_turns(self, turns: list[PreparedTurn]) -> dict[str, TypeScore]:
        """Highest-probability instance per type for one call."""
        return self.score_many([turns])[0]

    # ------------------------------------------------------------------ persistence
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"version": MODEL_VERSION, "seed": self.seed, "vectorizers": self.vectorizers,
                     "heads": self.heads, "train_stats": self.train_stats}, path)

    @classmethod
    def load(cls, path: Path) -> "ViolationModel":
        blob = joblib.load(path)
        if blob.get("version") != MODEL_VERSION:
            raise ValueError(f"model version {blob.get('version')} != {MODEL_VERSION}; retrain")
        model = cls(seed=blob["seed"])
        model.vectorizers, model.heads, model.train_stats = blob["vectorizers"], blob["heads"], blob["train_stats"]
        return model
