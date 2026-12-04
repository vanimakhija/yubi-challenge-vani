"""Synthetic, labelled collections-call transcripts for safety auditing."""

from .builder import VIOLATION_TYPES
from .dataset import generate_dataset

__all__ = ["VIOLATION_TYPES", "generate_dataset"]
