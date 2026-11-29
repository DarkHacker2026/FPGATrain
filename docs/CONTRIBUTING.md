# Contributing to FPGATrain

Thank you for contributing to FPGATrain!

## Principles
1. **Bit-exactness first:** Any change to RTL arithmetic or rounding must update `docs/fixed_point_spec.md`, the canonical Python reference under `src/fpgatrain/`, and `cocotb` tests together.
2. **Single numerical implementation:** Canonical Python math lives strictly in `src/fpgatrain/`. Never duplicate fixed-point arithmetic across files.
3. **Verilog-2001 discipline:** All RTL in `rtl/` must use the `ft_` prefix, synchronous active-high `rst`, valid/ready streaming handshakes, and zero vendor-specific primitives.
4. **Honest reporting:** Never fabricate or extrapolate measurements. Label simulated, post-synthesis, board-measured, and `NOT MEASURED` values explicitly.
5. **Dual licensing:**
   - Python, scripts, docs, and testbenches: `SPDX-License-Identifier: Apache-2.0`
   - Verilog RTL and hardware files: `SPDX-License-Identifier: CERN-OHL-P-2.0`

## Developer Workflow

```bash
git clone https://github.com/<your-org>/fpgatrain.git
cd fpgatrain
pip install -e ".[dev]"
python -m pytest -q
python -m ruff check .
python scripts/check_licenses.py
python scripts/check_fixed_point_spec.py
python scripts/check_lfsr_polynomial.py
python scripts/check_docs.py
```

Record significant design choices in [DECISIONS.md](DECISIONS.md).
