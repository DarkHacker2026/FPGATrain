# SPDX-License-Identifier: Apache-2.0
"""Canonical fixed-point quantization and stochastic-rounding primitives."""

from fpgatrain.quant.fixed_point import (
    FixedPointConfig,
    accumulate,
    dequantize,
    max_int,
    min_int,
    multiply,
    quantize,
    requantize,
    saturate_or_wrap,
)
from fpgatrain.quant.rounding import (
    ROUND_NEAREST,
    ROUND_STOCHASTIC,
    ROUND_TRUNCATE,
    round_shift,
)
from fpgatrain.quant.stochastic import LFSR_TAPS, LfsrPrng, RngStreams, derive_stream_seed

__all__ = [
    "FixedPointConfig",
    "LFSR_TAPS",
    "LfsrPrng",
    "ROUND_NEAREST",
    "ROUND_STOCHASTIC",
    "ROUND_TRUNCATE",
    "RngStreams",
    "accumulate",
    "dequantize",
    "derive_stream_seed",
    "max_int",
    "min_int",
    "multiply",
    "quantize",
    "requantize",
    "round_shift",
    "saturate_or_wrap",
]
