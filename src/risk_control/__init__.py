"""
Risk control module for adaptive hypothesis selection.

Provides LTT (Learn Then Test), CRC (Conformal Risk Control), and Pareto testing
for selecting the number of ASR hypotheses passed to an LLM with statistical guarantees.
"""

from .scores import (
    AdaptiveScoreNormalizer,
    phi_gamma,
    softmax_tau,
    select_set_size,
)
from .ltt import run_ltt
from .crc import run_crc
from .pareto import run_pareto_testing

__all__ = [
    "AdaptiveScoreNormalizer",
    "phi_gamma",
    "softmax_tau",
    "select_set_size",
    "run_ltt",
    "run_crc",
    "run_pareto_testing",
]
