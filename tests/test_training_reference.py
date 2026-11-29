# SPDX-License-Identifier: Apache-2.0
"""Tests for end-to-end integer train_step reproducibility and no-float enforcement."""

from __future__ import annotations

import copy

import pytest

from fpgatrain import MLP, SGD, FixedPointConfig, RngStreams, train_step


def _cfg(rounding: str = "stochastic") -> FixedPointConfig:
    return FixedPointConfig(
        act_width=8,
        act_frac=4,
        weight_width=8,
        weight_frac=4,
        grad_width=12,
        grad_frac=8,
        accum_width=20,
        accum_frac=8,
        optimizer_state_width=16,
        optimizer_state_frac=8,
        rounding=rounding,  # type: ignore[arg-type]
        saturation=True,
        stochastic_seed=0xA5A5,
        stochastic_lfsr_width=16,
    )


def test_train_step_reproducibility() -> None:
    cfg = _cfg("stochastic")
    m1 = MLP([8, 4, 3], loss="mse", config=cfg, init_seed=1234)
    m2 = copy.deepcopy(m1)

    opt = SGD(lr_shift=-7)
    s1 = RngStreams(cfg.stochastic_seed, cfg.stochastic_lfsr_width)
    s2 = RngStreams(cfg.stochastic_seed, cfg.stochastic_lfsr_width)

    batch_x = [[16, 0, 8, -4, 4, 0, 12, 2], [4, 16, 0, 8, -8, 4, 0, 6]]
    batch_y = [1, 2]

    for _ in range(5):
        r1 = train_step(m1, batch_x, batch_y, optimizer=opt, rng_streams=s1)
        r2 = train_step(m2, batch_x, batch_y, optimizer=opt, rng_streams=s2)
        assert r1 == r2

    for l1, l2 in zip(m1.linear_layers, m2.linear_layers, strict=True):
        assert l1.weights == l2.weights
        assert l1.bias == l2.bias
    assert s1.snapshot_words_consumed() == s2.snapshot_words_consumed()


def test_no_float_in_training_path() -> None:
    cfg = _cfg("nearest")
    m = MLP([4, 3, 2], loss="mse", config=cfg, init_seed=42)
    opt = SGD(lr_shift=-8)
    streams = RngStreams(cfg.stochastic_seed, cfg.stochastic_lfsr_width)

    # Passing float input activations into train_step must raise TypeError immediately.
    with pytest.raises(TypeError):
        train_step(m, [[1.0, 0.0, 0.5, 0.0]], [0], optimizer=opt, rng_streams=streams)  # type: ignore[list-item]

    # Passing valid Python ints produces pure Python int weights & biases.
    train_step(m, [[16, 0, 8, 0]], [0], optimizer=opt, rng_streams=streams)
    for layer in m.linear_layers:
        for row in layer.weights:
            assert all(type(v) is int for v in row)
        assert layer.bias is not None
        assert all(type(v) is int for v in layer.bias)
