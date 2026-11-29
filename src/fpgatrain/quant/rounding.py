# SPDX-License-Identifier: Apache-2.0
"""Bit-exact integer rounding modes: round-half-to-even, multiword stochastic, truncate."""

from __future__ import annotations

from fpgatrain.quant.stochastic import LfsrPrng

ROUND_NEAREST = 0
ROUND_STOCHASTIC = 1
ROUND_TRUNCATE = 2

_MODE_MAP: dict[str | int, int] = {
    "nearest": ROUND_NEAREST,
    "stochastic": ROUND_STOCHASTIC,
    "truncate": ROUND_TRUNCATE,
    "bypass": ROUND_TRUNCATE,
    ROUND_NEAREST: ROUND_NEAREST,
    ROUND_STOCHASTIC: ROUND_STOCHASTIC,
    ROUND_TRUNCATE: ROUND_TRUNCATE,
}


def normalize_round_mode(mode: str | int) -> int:
    """Normalize string or integer rounding mode to ``ROUND_*`` constant."""
    if isinstance(mode, bool) or mode not in _MODE_MAP:
        raise ValueError(f"Unsupported rounding mode {mode!r}")
    return _MODE_MAP[mode]


def require_int(value: object, name: str = "value") -> int:
    """Enforce that fixed-point inputs are pure Python ``int`` (never float or bool)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a Python int, got {type(value).__name__}")
    return value


def round_shift(
    x: int,
    shift: int,
    mode: str | int = ROUND_NEAREST,
    prng: LfsrPrng | None = None,
) -> int:
    """Arithmetic right shift of ``x`` by ``shift`` bits using exact integer rounding.

    - ``shift <= 0``: left shift by ``-shift``; consumes 0 LFSR words.
    - ``ROUND_NEAREST``: exact round-half-to-even; consumes 0 LFSR words.
    - ``ROUND_TRUNCATE``: floor toward -infinity; consumes 0 LFSR words.
    - ``ROUND_STOCHASTIC``: compares ``u < r`` using ``ceil(shift / prng.width)``
      LFSR words, always consuming those words even when ``r == 0``.
    """
    x = require_int(x, "x")
    shift = require_int(shift, "shift")
    mode_code = normalize_round_mode(mode)

    if shift <= 0:
        return x << (-shift)

    q = x >> shift
    r = x - (q << shift)

    if mode_code == ROUND_TRUNCATE:
        return q

    if mode_code == ROUND_NEAREST:
        half = 1 << (shift - 1)
        if r < half:
            return q
        if r > half:
            return q + 1
        return q if (q & 1) == 0 else q + 1

    # ROUND_STOCHASTIC
    if prng is None:
        raise ValueError("prng must be provided when rounding mode is stochastic")
    u = prng.next_bits(shift)
    return q + 1 if u < r else q
