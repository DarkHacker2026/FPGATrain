# SPDX-License-Identifier: Apache-2.0
"""Deterministic LFSR PRNG and isolated per-operation RNG streams."""

from __future__ import annotations

LFSR_TAPS: dict[int, tuple[int, ...]] = {
    8: (8, 6, 5, 4, 0),
    12: (12, 6, 4, 1, 0),
    16: (16, 14, 13, 11, 0),
    24: (24, 23, 22, 17, 0),
    32: (32, 22, 2, 1, 0),
}


def _splitmix64(x: int) -> int:
    """Deterministic 64-bit integer mixer for deriving independent stream seeds."""
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def derive_stream_seed(root_seed: int, stream_name: str, width: int) -> int:
    """Derive a nonzero ``width``-bit LFSR seed deterministically from root seed and name."""
    if width not in LFSR_TAPS:
        raise ValueError(f"Unsupported LFSR width {width}; expected one of {sorted(LFSR_TAPS)}")
    acc = _splitmix64(root_seed & 0xFFFFFFFFFFFFFFFF)
    for b in stream_name.encode("utf-8"):
        acc = _splitmix64(acc ^ b)
    mask = (1 << width) - 1
    seed = acc & mask
    return seed if seed != 0 else 1


class LfsrPrng:
    """Bit-exact Fibonacci LFSR matching ``ft_lfsr`` RTL behavior.

    After reset/init, ``state`` equals the nonzero ``width``-bit seed.
    Each ``next_word()`` call yields the current ``state`` and then advances
    the register by one clock step, matching synchronous RTL with zero startup stall.
    """

    def __init__(self, width: int = 16, seed: int = 0xA5A5) -> None:
        if width not in LFSR_TAPS:
            raise ValueError(f"Unsupported LFSR width {width}; expected one of {sorted(LFSR_TAPS)}")
        self.width = width
        self._mask = (1 << width) - 1
        self._tap_bits = tuple(t - 1 for t in LFSR_TAPS[width] if t > 0)
        if len(self._tap_bits) == 4:
            self._t0, self._t1, self._t2, self._t3 = self._tap_bits
        else:
            self._t0 = -1
        masked_seed = int(seed) & self._mask
        self.initial_seed = masked_seed if masked_seed != 0 else 1
        self.state = self.initial_seed
        self.words_consumed = 0

    def reset(self, seed: int | None = None) -> None:
        """Reset LFSR state to ``seed`` (or initial nonzero seed)."""
        if seed is None:
            self.state = self.initial_seed
        else:
            masked = int(seed) & self._mask
            self.state = masked if masked != 0 else 1
        self.words_consumed = 0

    def _advance(self) -> None:
        s = self.state
        if self._t0 >= 0:
            feedback = (
                (s >> self._t0) ^ (s >> self._t1) ^ (s >> self._t2) ^ (s >> self._t3)
            ) & 1
        else:
            feedback = 0
            for bit_idx in self._tap_bits:
                feedback ^= (s >> bit_idx) & 1
        self.state = ((s << 1) | feedback) & self._mask

    def _build_step_matrix(self) -> tuple[int, ...]:
        """Build WxW GF(2) transition matrix columns (one int mask per input bit)."""
        cols: list[int] = []
        for b in range(self.width):
            s = 1 << b
            fb = 0
            for bit_idx in self._tap_bits:
                fb ^= (s >> bit_idx) & 1
            cols.append(((s << 1) | fb) & self._mask)
        return tuple(cols)

    @staticmethod
    def _mat_vec(mat: tuple[int, ...], vec: int) -> int:
        res = 0
        b = 0
        while vec:
            if vec & 1:
                res ^= mat[b]
            vec >>= 1
            b += 1
        return res

    @staticmethod
    def _mat_mul(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(LfsrPrng._mat_vec(a, col) for col in b)

    def jump(self, steps: int) -> None:
        """Advance LFSR state by ``steps`` cycles in O(W^2 log steps) GF(2) arithmetic.

        Guaranteed bit-exact with calling ``next_word()`` ``steps`` times.
        """
        if steps <= 0:
            return
        if steps <= 4:
            for _ in range(steps):
                self._advance()
            self.words_consumed += steps
            return

        if not hasattr(self, "_pow_mats"):
            mats: list[tuple[int, ...]] = [self._build_step_matrix()]
            for _ in range(1, 32):
                mats.append(self._mat_mul(mats[-1], mats[-1]))
            self._pow_mats = tuple(mats)

        s = self.state
        rem = steps
        bit = 0
        while rem:
            if rem & 1:
                s = self._mat_vec(self._pow_mats[bit], s)
            rem >>= 1
            bit += 1
        self.state = s
        self.words_consumed += steps

    def next_word(self) -> int:
        """Return the current ``width``-bit LFSR word and advance once."""
        out = self.state
        self._advance()
        self.words_consumed += 1
        return out

    def next_bits(self, num_bits: int) -> int:
        """Construct an unsigned ``num_bits`` random word from ``ceil(num_bits / width)`` words.

        The first LFSR word occupies the least-significant bits, subsequent words
        occupy higher bits, and the concatenation is sliced to the lowest ``num_bits`` bits.
        """
        if num_bits <= 0:
            return 0
        word_count = (num_bits + self.width - 1) // self.width
        concat = 0
        for idx in range(word_count):
            concat |= self.next_word() << (idx * self.width)
        return concat & ((1 << num_bits) - 1)


class RngStreams:
    """Collection of isolated per-operation LFSR streams derived from a single root seed."""

    def __init__(self, root_seed: int, lfsr_width: int = 16) -> None:
        self.root_seed = int(root_seed)
        self.lfsr_width = int(lfsr_width)
        self._streams: dict[str, LfsrPrng] = {}

    def get(self, name: str) -> LfsrPrng:
        """Return the isolated ``LfsrPrng`` for ``name``, creating it on first access."""
        prng = self._streams.get(name)
        if prng is None:
            seed = derive_stream_seed(self.root_seed, name, self.lfsr_width)
            prng = LfsrPrng(width=self.lfsr_width, seed=seed)
            self._streams[name] = prng
        return prng

    def total_words_consumed(self) -> int:
        """Return total LFSR words consumed across all active streams."""
        return sum(s.words_consumed for s in self._streams.values())

    def snapshot_words_consumed(self) -> dict[str, int]:
        """Return per-stream LFSR word consumption counts."""
        return {name: s.words_consumed for name, s in sorted(self._streams.items())}
