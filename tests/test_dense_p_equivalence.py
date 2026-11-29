# SPDX-License-Identifier: Apache-2.0
"""Verify P=1, P=2, P=4 tile/lane reduction equivalence with dense_forward."""

from __future__ import annotations

import math
import random

from fpgatrain.quant import FixedPointConfig, LfsrPrng, requantize, saturate_or_wrap
from fpgatrain.reference import dense_backward_rtl, dense_forward


def _tiled_dense_forward(
    inputs: list[int],
    weights: list[list[int]],
    bias: list[int] | None,
    cfg: FixedPointConfig,
    *,
    p_lanes: int,
    seed: int,
) -> tuple[list[int], int]:
    prng = LfsrPrng(width=cfg.stochastic_lfsr_width, seed=seed)
    in_dim = len(inputs)
    num_tiles = math.ceil(in_dim / p_lanes)
    outs: list[int] = []
    sat_total = 0
    for o, w_row in enumerate(weights):
        acc = 0
        if bias is not None:
            acc, sat_b = requantize(
                bias[o],
                cfg.weight_frac,
                cfg.accum_width,
                cfg.accum_frac,
                rounding=cfg.rounding,
                saturation=cfg.saturation,
                prng=prng,
                return_sat=True,
            )
            if sat_b:
                sat_total += 1
        for tile in range(num_tiles):
            for lane in range(p_lanes):
                idx = tile * p_lanes + lane
                if idx < in_dim:
                    prod = inputs[idx] * w_row[idx]
                    acc, sat = saturate_or_wrap(acc + prod, cfg.accum_width, cfg.saturation)
                    if sat:
                        sat_total += 1
        out_val, sat_out = requantize(
            acc,
            cfg.accum_frac,
            cfg.act_width,
            cfg.act_frac,
            rounding=cfg.rounding,
            saturation=cfg.saturation,
            prng=prng,
            return_sat=True,
        )
        if sat_out:
            sat_total += 1
        outs.append(out_val)
    return outs, sat_total


def test_p_lane_equivalence_no_saturation_and_with_saturation() -> None:
    cfg = FixedPointConfig(
        act_width=16,
        act_frac=10,
        weight_width=16,
        weight_frac=10,
        grad_width=16,
        grad_frac=12,
        accum_width=38,
        accum_frac=20,
        optimizer_state_width=16,
        optimizer_state_frac=12,
        rounding="stochastic",
        saturation=True,
        stochastic_seed=0xA5A5,
        stochastic_lfsr_width=16,
    )
    rng = random.Random(20261129)
    x = [rng.randint(-4096, 4096) for _ in range(5)]
    w = [[rng.randint(-4096, 4096) for _ in range(5)] for _ in range(3)]
    b = [rng.randint(-4096, 4096) for _ in range(3)]

    y_ref, sat_ref = dense_forward(x, w, b, cfg, prng=LfsrPrng(width=16, seed=0xA5A5))
    assert sat_ref == 0
    for p in (1, 2, 4):
        y_p, sat_p = _tiled_dense_forward(x, w, b, cfg, p_lanes=p, seed=0xA5A5)
        assert y_p == y_ref and sat_p == 0

    # Also verify narrow accumulator saturation matches identically under ascending lane order
    cfg_sat = FixedPointConfig(
        act_width=8,
        act_frac=4,
        weight_width=8,
        weight_frac=4,
        grad_width=8,
        grad_frac=4,
        accum_width=12,
        accum_frac=8,
        optimizer_state_width=8,
        optimizer_state_frac=4,
        rounding="nearest",
        saturation=True,
        stochastic_seed=0xA5A5,
        stochastic_lfsr_width=16,
    )
    x_sat = [100, 100, -100, 100, 100]
    w_sat = [[100, 100, 100, 100, 100]]
    y_sat_ref, sat_cnt_ref = dense_forward(x_sat, w_sat, [0], cfg_sat)
    assert sat_cnt_ref > 0
    for p in (1, 2, 4):
        y_sat_p, sat_cnt_p = _tiled_dense_forward(
            x_sat, w_sat, [0], cfg_sat, p_lanes=p, seed=0xA5A5
        )
        assert y_sat_p == y_sat_ref and sat_cnt_p == sat_cnt_ref


def test_bwd_p_lane_equivalence_no_saturation_no_stochastic() -> None:
    rng = random.Random(20261129 + 99)
    x = [rng.randint(-1024, 1024) for _ in range(5)]
    g = [rng.randint(-1024, 1024) for _ in range(5)]
    w = [[rng.randint(-1024, 1024) for _ in range(5)] for _ in range(5)]
    wg_1, gin_1, wgs_1, gins_1 = dense_backward_rtl(
        g,
        x,
        w,
        act_frac=10,
        weight_frac=10,
        grad_out_frac=12,
        grad_in_width=16,
        grad_in_frac=12,
        weight_grad_width=16,
        weight_grad_frac=12,
        accum_width=38,
        accum_frac=22,
        p_lanes=1,
        rounding="nearest",
        saturation=True,
    )
    assert not wgs_1 and not gins_1
    for p in (2, 4):
        wg_p, gin_p, wgs_p, gins_p = dense_backward_rtl(
            g,
            x,
            w,
            act_frac=10,
            weight_frac=10,
            grad_out_frac=12,
            grad_in_width=16,
            grad_in_frac=12,
            weight_grad_width=16,
            weight_grad_frac=12,
            accum_width=38,
            accum_frac=22,
            p_lanes=p,
            rounding="nearest",
            saturation=True,
        )
        assert wg_p == wg_1 and gin_p == gin_1 and not wgs_p and not gins_p
