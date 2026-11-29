# SPDX-License-Identifier: Apache-2.0
"""Validate docs/fixed_point_spec.md completeness and specification invariants."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC_PATH = ROOT / "docs" / "fixed_point_spec.md"

REQUIRED_PHRASES = [
    "FixedPointConfig",
    "FT_ROUND_NEAREST",
    "FT_ROUND_STOCHASTIC",
    "FT_ROUND_TRUNCATE",
    "round-half-to-even",
    "ceil(s / LFSR_WIDTH)",
    "u < r",
    "x = -13, s = 2",
    "active-high `rst`",
    "Never use `rst_n`",
    "10{,}000",
    "TARGET MET",
]


def _spec_round_half_to_even(x: int, s: int) -> int:
    q = x >> s
    r = x - (q << s)
    half = 1 << (s - 1)
    if r < half:
        return q
    if r > half:
        return q + 1
    return q if (q % 2 == 0) else q + 1


def _spec_stochastic_round(x: int, s: int, u: int) -> int:
    q = x >> s
    r = x - (q << s)
    return q + 1 if u < r else q


def main() -> int:
    if not SPEC_PATH.exists():
        print(f"ERROR: Missing {SPEC_PATH}", file=sys.stderr)
        return 1

    text = SPEC_PATH.read_text(encoding="utf-8")
    missing = [p for p in REQUIRED_PHRASES if p not in text]
    if missing:
        print(f"ERROR: Missing required spec clauses: {missing}", file=sys.stderr)
        return 1

    # Verify round-half-to-even directed invariants (positive and negative ties)
    assert _spec_round_half_to_even(2, 2) == 0   # 0.5 -> 0 (even)
    assert _spec_round_half_to_even(6, 2) == 2   # 1.5 -> 2 (even)
    assert _spec_round_half_to_even(-2, 2) == 0  # -0.5 -> 0 (even)
    assert _spec_round_half_to_even(-6, 2) == -2 # -1.5 -> -2 (even)

    # Verify directed stochastic rounding example: x=-13, s=2 -> q=-4, r=3
    assert [_spec_stochastic_round(-13, 2, u) for u in range(4)] == [-3, -3, -3, -4]

    # Verify multiword LFSR word count formula
    assert math.ceil(2 / 16) == 1
    assert math.ceil(16 / 16) == 1
    assert math.ceil(17 / 16) == 2
    assert math.ceil(20 / 8) == 3

    print("check_fixed_point_spec: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
