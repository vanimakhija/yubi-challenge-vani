"""Layer 2: TF-IDF + logistic regression for fuzzy violation types.

Training lives in src.ml.train (run with `python -m src.ml.train`).
"""

from .model import TypeScore, ViolationModel

__all__ = ["TypeScore", "ViolationModel"]
