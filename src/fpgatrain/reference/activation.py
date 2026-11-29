# SPDX-License-Identifier: Apache-2.0
"""Bit-exact integer ReLU forward and backward reference operators."""

from __future__ import annotations

from fpgatrain.quant.rounding import require_int


def relu(x: list[int]) -> list[int]:
    """Fixed-point ReLU: returns ``v`` if ``v > 0`` else ``0`` (zero maps to ``0``)."""
    return [val if require_int(val, "x") > 0 else 0 for val in x]


def relu_grad(grad_out: list[int], pre_act: list[int]) -> list[int]:
    """Fixed-point ReLU gradient: passes ``grad_out`` iff ``pre_act > 0`` else ``0``."""
    if len(grad_out) != len(pre_act):
        raise ValueError(f"Length mismatch: {len(grad_out)} != {len(pre_act)}")
    return [
        require_int(g, "grad_out") if require_int(a, "pre_act") > 0 else 0
        for g, a in zip(grad_out, pre_act, strict=True)
    ]
