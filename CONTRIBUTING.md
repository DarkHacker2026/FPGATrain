# Contributing to FPGATrain

Thank you for contributing to **FPGATrain**!

## Development Setup

```bash
git clone https://github.com/DarkHacker2026/FPGATrain.git
cd FPGATrain
pip install -e ".[dev]"
```

For RTL linting, `cocotb` verification, and FuseSoC simulation, use the provided Docker image:

```bash
docker build -t fpgatrain-verify .
```

## Code & License Standards

- **Python:** Formatted and linted with `ruff` (`line-length = 100`), type-checked with `mypy src tests scripts`, and tested with `pytest`. Every `.py` file must carry `# SPDX-License-Identifier: Apache-2.0`.
- **Verilog-2001 RTL:** All RTL files under `rtl/` use synchronous active-high `rst`, `ft_` naming, zero vendor-specific primitives, and `// SPDX-License-Identifier: CERN-OHL-P-2.0`.

## Running Checks

```bash
docker run --rm -v "${PWD}:/work" -w /work fpgatrain-verify bash -c "mypy src tests scripts && make verify && make fusesoc-check"
```

## Pull Request Checklist

1. All `pytest`, `ruff`, `mypy`, and Verilator lint checks pass.
2. Any RTL or reference arithmetic change passes `make cocotb` with `0` mismatches.
3. `python scripts/check_docs.py` and `python scripts/check_licenses.py` pass.
4. Design decisions are recorded in [`docs/DECISIONS.md`](docs/DECISIONS.md).
