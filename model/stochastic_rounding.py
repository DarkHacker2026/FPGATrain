# SPDX-License-Identifier: Apache-2.0
"""Thin re-export wrapper for ``fpgatrain.quant.stochastic`` and ``rounding``."""

from fpgatrain.quant.rounding import ROUND_NEAREST, ROUND_STOCHASTIC, ROUND_TRUNCATE, round_shift
from fpgatrain.quant.stochastic import LFSR_TAPS, LfsrPrng, RngStreams

__all__ = [
    "LFSR_TAPS",
    "LfsrPrng",
    "ROUND_NEAREST",
    "ROUND_STOCHASTIC",
    "ROUND_TRUNCATE",
    "RngStreams",
    "round_shift",
]
