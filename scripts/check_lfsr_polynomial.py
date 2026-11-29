# SPDX-License-Identifier: Apache-2.0
"""Mathematically verify maximal-period LFSR primitive polynomials over GF(2)."""

from __future__ import annotations

import sys

# Polynomial represented by bitmask of exponents (excluding x^W term, including x^0=1).
# Example: x^16 + x^14 + x^13 + x^11 + 1 -> taps (14, 13, 11, 0) + degree 16.
LFSR_POLYNOMIALS: dict[int, tuple[int, ...]] = {
    8: (8, 6, 5, 4, 0),
    12: (12, 6, 4, 1, 0),
    16: (16, 14, 13, 11, 0),
    24: (24, 23, 22, 17, 0),
    32: (32, 22, 2, 1, 0),
}

# Exact prime factors of (2^W - 1) for each supported width
PRIME_FACTORS: dict[int, tuple[int, ...]] = {
    8: (3, 5, 17),
    12: (3, 5, 7, 13),
    16: (3, 5, 17, 257),
    24: (3, 5, 7, 13, 17, 241),
    32: (3, 5, 17, 257, 65537),
}


def poly_from_exponents(exponents: tuple[int, ...]) -> int:
    mask = 0
    for e in exponents:
        mask ^= 1 << e
    return mask


def gf2_mul_mod(a: int, b: int, mod_poly: int, degree: int) -> int:
    """Multiply two polynomials in GF(2)[x] modulo mod_poly of given degree."""
    res = 0
    top_bit = 1 << degree
    while b:
        if b & 1:
            res ^= a
        b >>= 1
        a <<= 1
        if a & top_bit:
            a ^= mod_poly
    return res


def gf2_pow_x(exp: int, mod_poly: int, degree: int) -> int:
    """Compute x^exp mod mod_poly in GF(2)[x]."""
    res = 1
    base = 2  # x
    while exp > 0:
        if exp & 1:
            res = gf2_mul_mod(res, base, mod_poly, degree)
        base = gf2_mul_mod(base, base, mod_poly, degree)
        exp >>= 1
    return res


def is_primitive_gf2(degree: int, exponents: tuple[int, ...]) -> bool:
    """Return True iff the GF(2) polynomial is primitive (maximal period 2^degree - 1)."""
    if exponents[0] != degree or exponents[-1] != 0:
        return False
    mod_poly = poly_from_exponents(exponents)
    order = (1 << degree) - 1

    # Condition 1: x^(2^W - 1) == 1 mod P(x)
    if gf2_pow_x(order, mod_poly, degree) != 1:
        return False

    # Condition 2: x^((2^W - 1)/p) != 1 mod P(x) for every prime factor p
    for p in PRIME_FACTORS[degree]:
        if order % p != 0:
            return False
        if gf2_pow_x(order // p, mod_poly, degree) == 1:
            return False
    return True


def main() -> int:
    for width, exps in LFSR_POLYNOMIALS.items():
        if not is_primitive_gf2(width, exps):
            print(
                f"ERROR: LFSR polynomial for width={width} {exps} is NOT primitive!",
                file=sys.stderr,
            )
            return 1
        print(f"LFSR width={width:2d} taps={exps}: primitive (period 2^{width}-1) PASS")
    print("check_lfsr_polynomial: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
