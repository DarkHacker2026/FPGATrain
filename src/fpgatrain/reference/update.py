# SPDX-License-Identifier: Apache-2.0
"""Bit-exact integer SGD, momentum, and gradient-clipping operators."""

from __future__ import annotations

from fpgatrain.quant.fixed_point import FixedPointConfig, saturate_or_wrap
from fpgatrain.quant.rounding import (
    ROUND_STOCHASTIC,
    normalize_round_mode,
    require_int,
    round_shift,
)
from fpgatrain.quant.stochastic import LfsrPrng


def clip_gradient(grads: list[int], clip_max: int) -> tuple[list[int], int]:
    """Clamp integer gradient vector symmetrically to ``[-clip_max, +clip_max]``."""
    clip_max = require_int(clip_max, "clip_max")
    if clip_max <= 0:
        raise ValueError(f"clip_max must be > 0, got {clip_max}")
    clipped: list[int] = []
    clip_count = 0
    for g in grads:
        gv = require_int(g, "grad")
        if gv > clip_max:
            clipped.append(clip_max)
            clip_count += 1
        elif gv < -clip_max:
            clipped.append(-clip_max)
            clip_count += 1
        else:
            clipped.append(gv)
    return clipped, clip_count


def sgd_update(
    weights: list[list[int]],
    grads: list[list[int]],
    *,
    lr_shift: int,
    config: FixedPointConfig,
    freeze: bool = False,
    prng: LfsrPrng | None = None,
) -> tuple[list[list[int]], int, int, int]:
    """Apply power-of-two SGD update ``w_new = w - round(grad * 2^lr_shift)``.

    ``lr_shift`` is signed (e.g. ``-8`` represents learning rate ``2^-8``).
    Even when ``grad == 0``, stochastic rounding still advances the LFSR by
    ``ceil(shift / lfsr_width)`` words per weight in accordance with the spec.
    """
    if len(weights) != len(grads):
        raise ValueError(f"Row mismatch: {len(weights)} != {len(grads)}")

    out_dim = len(weights)
    in_dim = len(weights[0]) if out_dim > 0 else 0
    total_updates = out_dim * in_dim

    if freeze:
        return [row[:] for row in weights], 0, total_updates, total_updates

    effective_grad_frac = config.grad_frac - require_int(lr_shift, "lr_shift")
    shift = effective_grad_frac - config.weight_frac
    is_stochastic = shift > 0 and normalize_round_mode(config.rounding) == ROUND_STOCHASTIC

    new_weights: list[list[int]] = []
    sat_count = 0
    zero_updates = 0

    for i in range(out_dim):
        w_row = weights[i]
        g_row = grads[i]
        if len(w_row) != len(g_row):
            raise ValueError(f"Column mismatch in row {i}: {len(w_row)} != {len(g_row)}")
        for w_v, g_v in zip(w_row, g_row, strict=True):
            require_int(w_v, "weight")
            require_int(g_v, "grad")

    mode_code = normalize_round_mode(config.rounding)
    lo_w = -(1 << (config.weight_width - 1))
    hi_w = (1 << (config.weight_width - 1)) - 1
    mod_w = 1 << config.weight_width
    sat_w = config.saturation

    if is_stochastic:
        if prng is None:
            raise ValueError("prng must be provided when rounding mode is stochastic")
        words_per_op = (shift + prng.width - 1) // prng.width
        shift_mask = (1 << shift) - 1
        lfsr_w = prng.width
        lfsr_mask = prng._mask
        t0, t1, t2, t3 = prng._t0, prng._t1, prng._t2, prng._t3

        for i in range(out_dim):
            w_row = weights[i]
            g_row = grads[i]
            new_row: list[int] = []
            s_lfsr = prng.state
            for j in range(in_dim):
                w_val = w_row[j]
                g_val = g_row[j]
                if words_per_op == 1:
                    u_word = s_lfsr
                    if t0 >= 0:
                        fb = ((s_lfsr >> t0) ^ (s_lfsr >> t1) ^ (s_lfsr >> t2) ^ (s_lfsr >> t3)) & 1
                    else:
                        fb = 0
                        for tb in prng._tap_bits:
                            fb ^= (s_lfsr >> tb) & 1
                    s_lfsr = ((s_lfsr << 1) | fb) & lfsr_mask
                    u = u_word & shift_mask
                else:
                    u_concat = 0
                    for w_idx in range(words_per_op):
                        u_concat |= s_lfsr << (w_idx * lfsr_w)
                        if t0 >= 0:
                            fb = (
                                (s_lfsr >> t0)
                                ^ (s_lfsr >> t1)
                                ^ (s_lfsr >> t2)
                                ^ (s_lfsr >> t3)
                            ) & 1
                        else:
                            fb = 0
                            for tb in prng._tap_bits:
                                fb ^= (s_lfsr >> tb) & 1
                        s_lfsr = ((s_lfsr << 1) | fb) & lfsr_mask
                    u = u_concat & shift_mask

                if g_val == 0:
                    zero_updates += 1
                    new_row.append(w_val)
                    continue
                x = -g_val
                q = x >> shift
                r = x - (q << shift)
                delta = q + 1 if u < r else q
                if delta == 0:
                    zero_updates += 1
                    new_row.append(w_val)
                    continue
                w_new = w_val + delta
                if w_new > hi_w or w_new < lo_w:
                    sat_count += 1
                    if sat_w:
                        w_new = hi_w if w_new > hi_w else lo_w
                    else:
                        w_new = ((w_new - lo_w) & (mod_w - 1)) + lo_w
                new_row.append(w_new)
            prng.state = s_lfsr
            prng.words_consumed += in_dim * words_per_op
            new_weights.append(new_row)
    else:
        for i in range(out_dim):
            w_row = weights[i]
            g_row = grads[i]
            new_row = []
            for j in range(in_dim):
                w_val = w_row[j]
                g_val = g_row[j]
                if g_val == 0:
                    new_row.append(w_val)
                    zero_updates += 1
                    continue
                delta = round_shift(-g_val, shift, mode=mode_code, prng=prng)
                if delta == 0:
                    zero_updates += 1
                    new_row.append(w_val)
                    continue
                w_new = w_val + delta
                if w_new > hi_w or w_new < lo_w:
                    sat_count += 1
                    if sat_w:
                        w_new = hi_w if w_new > hi_w else lo_w
                    else:
                        w_new = ((w_new - lo_w) & (mod_w - 1)) + lo_w
                new_row.append(w_new)
            new_weights.append(new_row)

    return new_weights, sat_count, zero_updates, total_updates


def sgd_momentum_update(
    weights: list[list[int]],
    grads: list[list[int]],
    velocity: list[list[int]],
    *,
    lr_shift: int,
    momentum_shift: int,
    config: FixedPointConfig,
    freeze: bool = False,
    prng: LfsrPrng | None = None,
) -> tuple[list[list[int]], list[list[int]], int, int, int]:
    """SGD with shift-based momentum ``v <- (1 - 2^-momentum_shift) * v + grad * 2^lr_shift``.

    Velocity lives in ``(optimizer_state_width, optimizer_state_frac)``.
    """
    if len(weights) != len(grads) or len(weights) != len(velocity):
        raise ValueError("Shape mismatch between weights, grads, and velocity")

    out_dim = len(weights)
    in_dim = len(weights[0]) if out_dim > 0 else 0
    total_updates = out_dim * in_dim

    if freeze:
        return (
            [r[:] for r in weights],
            [r[:] for r in velocity],
            0,
            total_updates,
            total_updates,
        )

    eff_grad_frac = config.grad_frac - require_int(lr_shift, "lr_shift")
    g_shift = eff_grad_frac - config.optimizer_state_frac
    w_shift = config.optimizer_state_frac - config.weight_frac
    mode_code = normalize_round_mode(config.rounding)
    is_stochastic = mode_code == ROUND_STOCHASTIC

    for i in range(out_dim):
        for w_v, g_v, v_v in zip(weights[i], grads[i], velocity[i], strict=True):
            require_int(w_v, "weight")
            require_int(g_v, "grad")
            require_int(v_v, "velocity")

    lo_v = -(1 << (config.optimizer_state_width - 1))
    hi_v = (1 << (config.optimizer_state_width - 1)) - 1
    mod_v = 1 << config.optimizer_state_width
    lo_w = -(1 << (config.weight_width - 1))
    hi_w = (1 << (config.weight_width - 1)) - 1
    mod_w = 1 << config.weight_width
    sat_mode = config.saturation
    half_m = 1 << (momentum_shift - 1) if momentum_shift > 0 else 0

    new_weights: list[list[int]] = []
    new_velocity: list[list[int]] = []
    sat_count = 0
    zero_updates = 0

    for i in range(out_dim):
        w_row, g_row, v_row = weights[i], grads[i], velocity[i]
        nw_row: list[int] = []
        nv_row: list[int] = []
        for j in range(in_dim):
            w_val = w_row[j]
            g_val = g_row[j]
            v_val = v_row[j]

            if v_val == 0 and g_val == 0 and not is_stochastic:
                zero_updates += 1
                nw_row.append(w_val)
                nv_row.append(0)
                continue

            if momentum_shift <= 0:
                v_dec_term = v_val << (-momentum_shift)
            else:
                q_m = v_val >> momentum_shift
                r_m = v_val - (q_m << momentum_shift)
                if r_m < half_m:
                    v_dec_term = q_m
                elif r_m > half_m:
                    v_dec_term = q_m + 1
                else:
                    v_dec_term = q_m if (q_m & 1) == 0 else q_m + 1
            v_decay = v_val - v_dec_term

            g_scaled = round_shift(g_val, g_shift, mode=mode_code, prng=prng)
            v_new = v_decay + g_scaled
            if v_new > hi_v or v_new < lo_v:
                sat_count += 1
                if sat_mode:
                    v_new = hi_v if v_new > hi_v else lo_v
                else:
                    v_new = ((v_new - lo_v) & (mod_v - 1)) + lo_v

            delta = round_shift(-v_new, w_shift, mode=mode_code, prng=prng)
            if delta > hi_w or delta < lo_w:
                sat_count += 1
                if sat_mode:
                    delta = hi_w if delta > hi_w else lo_w
                else:
                    delta = ((delta - lo_w) & (mod_w - 1)) + lo_w

            if delta == 0:
                zero_updates += 1
                nw_row.append(w_val)
            else:
                w_new = w_val + delta
                if w_new > hi_w or w_new < lo_w:
                    sat_count += 1
                    if sat_mode:
                        w_new = hi_w if w_new > hi_w else lo_w
                    else:
                        w_new = ((w_new - lo_w) & (mod_w - 1)) + lo_w
                nw_row.append(w_new)
            nv_row.append(v_new)
        new_weights.append(nw_row)
        new_velocity.append(nv_row)

    return new_weights, new_velocity, sat_count, zero_updates, total_updates


def pow2_scale_rtl(
    value: int,
    *,
    in_frac: int,
    out_width: int,
    out_frac: int,
    scale_shift: int,
    rounding: str | int = "nearest",
    saturation: bool = True,
    prng: LfsrPrng | None = None,
) -> tuple[int, bool]:
    """Bit-exact reference for ``rtl/ft_pow2_scale.v``: ``round(value * 2^scale_shift)``."""
    v = require_int(value, "value")
    int_shift = require_int(scale_shift, "scale_shift") - in_frac + out_frac
    if int_shift >= 0:
        return saturate_or_wrap(v << int_shift, out_width, saturation)
    rounded = round_shift(v, -int_shift, mode=rounding, prng=prng)
    return saturate_or_wrap(rounded, out_width, saturation)


def sgd_step_rtl(
    weight_in: int,
    grad_in: int,
    *,
    weight_width: int,
    weight_frac: int,
    grad_frac: int,
    lr_shift: int,
    freeze: bool = False,
    rounding: str | int = "nearest",
    saturation: bool = True,
    prng: LfsrPrng | None = None,
) -> tuple[int, bool]:
    """Bit-exact plain-SGD reference for ``rtl/ft_sgd_update.v`` (``USE_MOMENTUM=0``)."""
    w = require_int(weight_in, "weight_in")
    g = require_int(grad_in, "grad_in")
    if freeze:
        return w, False
    w_step, sat_step = pow2_scale_rtl(
        g,
        in_frac=grad_frac,
        out_width=weight_width,
        out_frac=weight_frac,
        scale_shift=lr_shift,
        rounding=rounding,
        saturation=saturation,
        prng=prng,
    )
    w_out, sat_out = saturate_or_wrap(w - w_step, weight_width, saturation)
    return w_out, (sat_step or sat_out)


def momentum_weight_update_rtl(
    weight_in: int,
    momentum_in: int,
    *,
    weight_width: int,
    weight_frac: int,
    opt_state_frac: int,
    freeze: bool = False,
    rounding: str | int = "nearest",
    saturation: bool = True,
    prng: LfsrPrng | None = None,
) -> tuple[int, bool]:
    """Bit-exact momentum-aware weight update for ``rtl/ft_sgd_update.v`` (``USE_MOMENTUM=1``)."""
    w = require_int(weight_in, "weight_in")
    m = require_int(momentum_in, "momentum_in")
    if freeze:
        return w, False
    w_step, sat_step = pow2_scale_rtl(
        m,
        in_frac=opt_state_frac,
        out_width=weight_width,
        out_frac=weight_frac,
        scale_shift=0,
        rounding=rounding,
        saturation=saturation,
        prng=prng,
    )
    w_out, sat_out = saturate_or_wrap(w - w_step, weight_width, saturation)
    return w_out, (sat_step or sat_out)


def momentum_step_rtl(
    momentum_in: int,
    grad_in: int,
    *,
    opt_state_width: int,
    opt_state_frac: int,
    grad_frac: int,
    lr_shift: int,
    momentum_shift: int,
    freeze: bool = False,
    rounding: str | int = "nearest",
    saturation: bool = True,
    prng: LfsrPrng | None = None,
) -> tuple[int, bool]:
    """Bit-exact velocity-only reference for ``rtl/ft_momentum.v``."""
    m = require_int(momentum_in, "momentum_in")
    g = require_int(grad_in, "grad_in")
    if freeze:
        return m, False
    v_decayed, sat_d = pow2_scale_rtl(
        m,
        in_frac=opt_state_frac,
        out_width=opt_state_width + 1,
        out_frac=opt_state_frac,
        scale_shift=-momentum_shift,
        rounding=rounding,
        saturation=saturation,
        prng=prng,
    )
    g_scaled, sat_g = pow2_scale_rtl(
        g,
        in_frac=grad_frac,
        out_width=opt_state_width + 1,
        out_frac=opt_state_frac,
        scale_shift=lr_shift,
        rounding=rounding,
        saturation=saturation,
        prng=prng,
    )
    v_out, sat_v = saturate_or_wrap(v_decayed + g_scaled, opt_state_width, saturation)
    return v_out, (sat_d or sat_g or sat_v)
