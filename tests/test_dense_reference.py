# SPDX-License-Identifier: Apache-2.0
"""Tests for dense forward/backward reference ordering, ReLU, and losses."""

from __future__ import annotations

from fpgatrain.quant import FixedPointConfig
from fpgatrain.reference import (
    dense_backward,
    dense_forward,
    mse_loss,
    mse_loss_grad,
    mse_target_positive,
    relu,
    relu_grad,
    softmax_cross_entropy_grad,
)


def _make_cfg(accum_width: int = 8, saturation: bool = True) -> FixedPointConfig:
    return FixedPointConfig(
        act_width=8,
        act_frac=4,
        weight_width=8,
        weight_frac=4,
        grad_width=12,
        grad_frac=8,
        accum_width=accum_width,
        accum_frac=8,
        optimizer_state_width=16,
        optimizer_state_frac=8,
        rounding="nearest",
        saturation=saturation,
        stochastic_seed=0xA5A5,
        stochastic_lfsr_width=16,
    )


def test_dense_forward_ascending_order() -> None:
    # With tight 8-bit accumulator [-128, 127], ascending order j=0,1,2 yields:
    # j=0: 10*10=100; j=1: 100+100=200 -> sat 127; j=2: 127-80=47 -> requant(47, 8->4)=3.
    # Reversed order would give (-80+100)+100 = 120 -> 8.
    cfg = _make_cfg(accum_width=8, saturation=True)
    out, sat = dense_forward([10, 10, -8], [[10, 10, 10]], None, cfg)
    assert out == [3]
    assert sat >= 1


def test_dense_backward_transpose_access() -> None:
    # weights shape [out_dim=2][in_dim=3]
    # grad_in[j] = sum_i grad_out[i] * weights[i][j]
    cfg = _make_cfg(accum_width=24, saturation=True)
    weights = [
        [16, -32, 0],   # 1.0, -2.0, 0.0 in Q4.4
        [8, 16, 32],    # 0.5, 1.0, 2.0 in Q4.4
    ]
    inputs = [16, 8, -16]      # 1.0, 0.5, -1.0 in Q4.4
    grad_out = [256, -128]     # 1.0, -0.5 in Q4.8
    grad_in, grad_w, grad_b, sat = dense_backward(grad_out, inputs, weights, cfg)
    assert sat == 0
    # grad_in = [1.0*1.0 + (-0.5)*0.5, 1.0*(-2.0) + (-0.5)*1.0, 1.0*0 + (-0.5)*2.0]
    #         = [0.75, -2.5, -1.0] -> [192, -640, -256] in Q4.8
    assert grad_in == [192, -640, -256]
    # grad_w[0] = 1.0 * [1.0, 0.5, -1.0] -> [256, 128, -256]
    # grad_w[1] = -0.5 * [1.0, 0.5, -1.0] -> [-128, -64, 128]
    assert grad_w == [[256, 128, -256], [-128, -64, 128]]
    assert grad_b == [256, -128]


def test_relu_and_mse_and_approx_softmax() -> None:
    cfg = _make_cfg(accum_width=20, saturation=True)
    pre = [-5, 0, 16]
    assert relu(pre) == [0, 0, 16]
    assert relu_grad([10, 20, 30], pre) == [0, 0, 30]

    assert mse_target_positive(8, 4) == 16
    loss_q, _ = mse_loss([16, 0, 0], label=0, config=cfg)
    assert loss_q == 0
    g_mse, _ = mse_loss_grad([16, 8, 0], label=0, config=cfg)
    assert g_mse == [0, 128, 0]

    g_ce, _, tag = softmax_cross_entropy_grad([16, 0, 0], label=0, config=cfg)
    assert tag == "APPROXIMATE_LUT"
    assert g_ce[0] < 0 and g_ce[1] > 0 and g_ce[2] > 0
