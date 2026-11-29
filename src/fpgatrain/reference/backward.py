# SPDX-License-Identifier: Apache-2.0
"""Bit-exact dense backward propagation (input gradients & weight/bias gradients)."""

from __future__ import annotations

from fpgatrain.quant.fixed_point import (
    FixedPointConfig,
    accumulate,
    multiply,
    requantize,
    saturate_or_wrap,
)
from fpgatrain.quant.rounding import ROUND_STOCHASTIC, normalize_round_mode, require_int
from fpgatrain.quant.stochastic import LfsrPrng


def dense_backward(
    grad_out: list[int],
    inputs: list[int],
    weights: list[list[int]],
    config: FixedPointConfig,
    *,
    compute_grad_in: bool = True,
    prng: LfsrPrng | None = None,
) -> tuple[list[int] | None, list[list[int]], list[int], int]:
    """Compute backward dense gradients in deterministic ascending index order.

    - ``grad_in[j] = sum_{i=0}^{out_dim-1} grad_out[i] * weights[i][j]`` (transposed access)
    - ``grad_w[i][j] = grad_out[i] * inputs[j]`` requantized to ``(grad_width, grad_frac)``
    - ``grad_b[i] = grad_out[i]``
    """
    out_dim = len(weights)
    in_dim = len(inputs)
    if len(grad_out) != out_dim:
        raise ValueError(f"grad_out length {len(grad_out)} != out_dim {out_dim}")

    sat_total = 0
    grad_in: list[int] | None = None

    if compute_grad_in:
        grad_in = []
        din_prod_frac = config.grad_frac + config.weight_frac
        din_shift = din_prod_frac - config.accum_frac
        consumes_prng = (
            din_shift > 0 and normalize_round_mode(config.rounding) == ROUND_STOCHASTIC
        )
        for j in range(in_dim):
            acc = 0
            for i in range(out_dim):
                g_i = require_int(grad_out[i], "grad_out")
                w_ij = require_int(weights[i][j], "weight")
                if not consumes_prng and (g_i == 0 or w_ij == 0):
                    continue
                prod = multiply(g_i, w_ij)
                term, sat_t = requantize(
                    prod,
                    din_prod_frac,
                    config.accum_width,
                    config.accum_frac,
                    rounding=config.rounding,
                    saturation=config.saturation,
                    prng=prng,
                    return_sat=True,
                )
                if sat_t:
                    sat_total += 1
                acc, sat_a = accumulate(
                    acc,
                    term,
                    config.accum_width,
                    saturation=config.saturation,
                    return_sat=True,
                )
                if sat_a:
                    sat_total += 1
            din_j, sat_out = requantize(
                acc,
                config.accum_frac,
                config.grad_width,
                config.grad_frac,
                rounding=config.rounding,
                saturation=config.saturation,
                prng=prng,
                return_sat=True,
            )
            if sat_out:
                sat_total += 1
            grad_in.append(din_j)

    dw_prod_frac = config.grad_frac + config.act_frac
    dw_shift = dw_prod_frac - config.grad_frac
    dw_mode = normalize_round_mode(config.rounding)
    dw_consumes = dw_shift > 0 and dw_mode == ROUND_STOCHASTIC
    grad_w: list[list[int]] = []

    if not dw_consumes:
        for i in range(out_dim):
            g_i = require_int(grad_out[i], "grad_out")
            if g_i == 0:
                grad_w.append([0] * in_dim)
                continue
            row: list[int] = []
            for j in range(in_dim):
                a_j = require_int(inputs[j], "input")
                if a_j == 0:
                    row.append(0)
                    continue
                prod = multiply(g_i, a_j)
                gw_ij, sat_w = requantize(
                    prod,
                    dw_prod_frac,
                    config.grad_width,
                    config.grad_frac,
                    rounding=config.rounding,
                    saturation=config.saturation,
                    prng=prng,
                    return_sat=True,
                )
                if sat_w:
                    sat_total += 1
                row.append(gw_ij)
            grad_w.append(row)
    else:
        if prng is None:
            raise ValueError("prng must be provided when rounding mode is stochastic")
        words_per_op = (dw_shift + prng.width - 1) // prng.width
        lo_g = -(1 << (config.grad_width - 1))
        hi_g = (1 << (config.grad_width - 1)) - 1
        mod_g = 1 << config.grad_width
        sat_g = config.saturation
        shift_mask = (1 << dw_shift) - 1
        lfsr_mask = prng._mask
        tap_bits = prng._tap_bits

        nz_inputs = [(j, a) for j, a in enumerate(inputs) if a != 0]
        for i in range(out_dim):
            g_i = require_int(grad_out[i], "grad_out")
            if g_i == 0:
                # Zero gradient row: every entry is 0, but LFSR still consumes words_per_op * in_dim
                prng.jump(in_dim * words_per_op)
                grad_w.append([0] * in_dim)
                continue
            row = [0] * in_dim
            prev_j = -1
            for j, a_j in nz_inputs:
                gap = j - prev_j - 1
                if gap > 0:
                    steps_gap = gap * words_per_op
                    if steps_gap <= 8 and prng._t0 >= 0:
                        s_l = prng.state
                        t0, t1, t2, t3 = prng._t0, prng._t1, prng._t2, prng._t3
                        for _ in range(steps_gap):
                            fb_g = ((s_l >> t0) ^ (s_l >> t1) ^ (s_l >> t2) ^ (s_l >> t3)) & 1
                            s_l = ((s_l << 1) | fb_g) & lfsr_mask
                        prng.state = s_l
                        prng.words_consumed += steps_gap
                    else:
                        prng.jump(steps_gap)
                prev_j = j

                if words_per_op == 1:
                    u_word = prng.state
                    s_lfsr = prng.state
                    if prng._t0 >= 0:
                        fb = (
                            (s_lfsr >> prng._t0)
                            ^ (s_lfsr >> prng._t1)
                            ^ (s_lfsr >> prng._t2)
                            ^ (s_lfsr >> prng._t3)
                        ) & 1
                    else:
                        fb = 0
                        for tb in tap_bits:
                            fb ^= (s_lfsr >> tb) & 1
                    prng.state = ((s_lfsr << 1) | fb) & lfsr_mask
                    prng.words_consumed += 1
                    u = u_word & shift_mask
                else:
                    u = prng.next_bits(dw_shift)

                prod = g_i * a_j
                q = prod >> dw_shift
                r = prod - (q << dw_shift)
                rnd = q + 1 if u < r else q
                if rnd > hi_g or rnd < lo_g:
                    sat_total += 1
                    if sat_g:
                        rnd = hi_g if rnd > hi_g else lo_g
                    else:
                        rnd = ((rnd - lo_g) & (mod_g - 1)) + lo_g
                row[j] = rnd
            tail_gap = in_dim - 1 - prev_j
            if tail_gap > 0:
                prng.jump(tail_gap * words_per_op)
            grad_w.append(row)

    grad_b = [
        saturate_or_wrap(require_int(g, "grad_out"), config.grad_width, config.saturation)[0]
        for g in grad_out
    ]
    return grad_in, grad_w, grad_b, sat_total


def dense_backward_rtl(
    grad_out: list[int],
    inputs: list[int],
    weights: list[list[int]],
    *,
    act_frac: int,
    weight_frac: int,
    grad_out_frac: int,
    grad_in_width: int,
    grad_in_frac: int,
    weight_grad_width: int,
    weight_grad_frac: int,
    accum_width: int,
    accum_frac: int,
    p_lanes: int = 1,
    rounding: str | int = "nearest",
    saturation: bool = True,
    prng: LfsrPrng | None = None,
) -> tuple[list[list[int]], list[int], bool, bool]:
    """Exact two-stage RTL reference for ``rtl/ft_dense_bwd.v``.

    Stage 1 (``P=1``): emits ``weight_grad[o][i]`` in row-major order ``o=0..OUT-1, i=0..IN-1``.
    Stage 2 (``P=p_lanes``): emits ``grad_in[i]`` in ascending ``i=0..IN-1``, reducing
    ``o=0..OUT-1`` in ``P``-lane tiles with ``ACC_POLICY='saturate_each_add'``.
    Returns ``(weight_grad, grad_in, weight_grad_sat_flag, grad_in_sat_flag)``.
    """
    out_dim = len(weights)
    in_dim = len(inputs)
    if len(grad_out) != out_dim:
        raise ValueError(f"grad_out length {len(grad_out)} != out_dim {out_dim}")

    # Stage 1: Weight gradients in row-major order (o=0..OUT-1, i=0..IN-1)
    dw_prod_frac = act_frac + grad_out_frac
    weight_grad: list[list[int]] = []
    wg_sat = False
    for o in range(out_dim):
        g_o = require_int(grad_out[o], "grad_out")
        row: list[int] = []
        for i in range(in_dim):
            a_i = require_int(inputs[i], "input")
            prod = a_i * g_o
            gw, sat_w = requantize(
                prod,
                dw_prod_frac,
                weight_grad_width,
                weight_grad_frac,
                rounding=rounding,
                saturation=saturation,
                prng=prng,
                return_sat=True,
            )
            wg_sat = wg_sat or sat_w
            row.append(gw)
        weight_grad.append(row)

    # Stage 2: Input gradients in ascending i=0..IN-1 with P-lane tile reduction
    din_prod_frac = weight_frac + grad_out_frac
    num_tiles = (out_dim + p_lanes - 1) // p_lanes
    grad_in: list[int] = []
    gin_sat = False
    for i in range(in_dim):
        acc = 0
        for tile in range(num_tiles):
            for lane in range(p_lanes):
                o = tile * p_lanes + lane
                if o < out_dim:
                    w_oi = require_int(weights[o][i], "weight")
                    g_o = require_int(grad_out[o], "grad_out")
                    prod = w_oi * g_o
                    term, sat_t = requantize(
                        prod,
                        din_prod_frac,
                        accum_width,
                        accum_frac,
                        rounding=rounding,
                        saturation=saturation,
                        prng=prng,
                        return_sat=True,
                    )
                    acc, sat_a = accumulate(
                        acc,
                        term,
                        accum_width,
                        saturation=saturation,
                        return_sat=True,
                    )
                    gin_sat = gin_sat or sat_t or sat_a
        din_i, sat_out = requantize(
            acc,
            accum_frac,
            grad_in_width,
            grad_in_frac,
            rounding=rounding,
            saturation=saturation,
            prng=prng,
            return_sat=True,
        )
        gin_sat = gin_sat or sat_out
        grad_in.append(din_i)

    return weight_grad, grad_in, wg_sat, gin_sat
