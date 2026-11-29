# SPDX-License-Identifier: Apache-2.0
"""Thin re-export wrapper for ``fpgatrain.quant.fixed_point``."""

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

__all__ = [
    "FixedPointConfig",
    "accumulate",
    "dequantize",
    "max_int",
    "min_int",
    "multiply",
    "quantize",
    "requantize",
    "saturate_or_wrap",
]
