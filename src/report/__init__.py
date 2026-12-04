"""Evaluation metrics, benchmark and report writing."""

from .benchmark import machine_specs, run_benchmark
from .metrics import evaluate
from .robustness import noise_sweep
from .streaming import streaming_evaluation
from .writer import summary_rows, write_all

__all__ = ["evaluate", "machine_specs", "noise_sweep", "run_benchmark", "streaming_evaluation", "summary_rows",
           "write_all"]
