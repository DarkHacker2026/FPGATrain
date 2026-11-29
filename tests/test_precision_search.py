# SPDX-License-Identifier: Apache-2.0
"""Tests for PrecisionSearch staged determinism."""

from __future__ import annotations

import numpy as np

from fpgatrain import PrecisionSearch


def test_precision_search_determinism() -> None:
    rng = np.random.default_rng(7)
    x_tr = rng.integers(0, 256, size=(16, 12), dtype=np.uint8)
    y_tr = [int(v) for v in rng.integers(0, 3, size=16)]
    x_va = rng.integers(0, 256, size=(8, 12), dtype=np.uint8)
    y_va = [int(v) for v in rng.integers(0, 3, size=8)]
    x_te = rng.integers(0, 256, size=(8, 12), dtype=np.uint8)
    y_te = [int(v) for v in rng.integers(0, 3, size=8)]

    s1 = PrecisionSearch(layers=[12, 6, 3], seed=99, batch_size=4, epochs=1)
    s2 = PrecisionSearch(layers=[12, 6, 3], seed=99, batch_size=4, epochs=1)
    r1 = s1.run_staged(x_tr, y_tr, x_va, y_va, x_te, y_te)
    r2 = s2.run_staged(x_tr, y_tr, x_va, y_va, x_te, y_te)

    assert len(r1) == len(r2) > 0
    for c1, c2 in zip(r1, r2, strict=True):
        assert c1.to_dict() == c2.to_dict()
