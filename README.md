# FPGATrain

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSES/LICENSE-Apache-2.0.txt)
[![Hardware License: CERN-OHL-P-2.0](https://img.shields.io/badge/Hardware%20License-CERN--OHL--P--2.0-green.svg)](LICENSES/LICENSE-CERN-OHL-P-2.0.txt)
[![Status: v0.1.0-rc1](https://img.shields.io/badge/Status-v0.1.0--rc1-brightgreen.svg)](docs/roadmap.md)

**FPGATrain** is an open-source, Python-first toolkit and reusable Verilog-2001 RTL library for **bit-exact, parameterizable, low-precision on-chip neural-network training and continual adaptation on FPGAs**. It implements the complete on-chip training datapath—forward propagation, backpropagation, MSE loss gradients, momentum/SGD weight updates, multiword LFSR stochastic rounding, adaptive precision control, and continual-learning replay/task gating—with a single bit-exact Python reference verified step-for-step against RTL in `cocotb` and Verilator.

---

## Installation

```bash
# Clone repository
git clone https://github.com/DarkHacker2026/FPGATrain.git
cd FPGATrain

# Standard install
pip install .

# Editable developer install
pip install -e ".[dev]"

# Verify CLI
fpgatrain --version
```

No FPGA board or vendor synthesis tool is required for the default Python reference or Verilator simulation workflows.

---

## Quickstart (Python API & Runtime)

```python
from fpgatrain import MLPConfig, SimulatedRuntime

cfg = MLPConfig()  # Promoted v0.1 16-bit fixed-point stochastic-rounding default

with SimulatedRuntime(cfg, backend="python") as rt:  # or backend="verilator"
    x = [40, -20, 60, -30]
    y = [80, -40, 20]
    pred = rt.predict(x)
    result = rt.train(x, y)
    print(result["backend"], result["predictions"], result["losses"], result["flags"])
```

See [`examples/end_to_end_quickstart.py`](examples/end_to_end_quickstart.py) for a complete runnable script.

---

## CLI Usage (`fpgatrain`)

```bash
# Show version and available commands
fpgatrain --version
fpgatrain --help

# Train using the bit-exact fixed-point reference
fpgatrain train --config examples/configs/v01_default.json --output results.json --steps 5

# Evaluate forward predictions
fpgatrain evaluate --config examples/configs/v01_default.json --input input.json --output predictions.json

# Generate reproducible RTL bundle + manifest.json + fpgatrain.core
fpgatrain generate-rtl --config examples/configs/v01_default.json --output rtl_out/

# Run Verilator cocotb simulation
fpgatrain simulate --config examples/configs/v01_default.json --top ft_mlp_trainer

# Run benchmark on a configuration
fpgatrain benchmark --config examples/configs/v01_default.json --output benchmark.json
```

---

## Verilator Simulation & Benchmarks

Using the pinned Docker environment (`fpgatrain-verify`):

```bash
docker build -t fpgatrain-verify .

# Full verification (ruff, Verilator lint, pytest, cocotb across all 16 RTL modules, spec/doc/license checks)
docker run --rm -v "${PWD}:/work" -w /work fpgatrain-verify make verify

# Run the 72-configuration Verilator + Python benchmark matrix
docker run --rm -v "${PWD}:/work" -w /work fpgatrain-verify bash -c \
  "PYTHONPATH=src python scripts/run_benchmarks.py --suite matrix --mode verilator --passes-ref 16 --passes-sim 16"
```

---

## FuseSoC Integration

`fpgatrain.core` (`fpgatrain:lib:ft_cores:0.1.0`) exposes all 16 verified RTL modules (`ft_lfsr` through `ft_mlp_trainer`) and `ft_pkg.vh` with zero board-specific dependencies:

```bash
fusesoc --cores-root . core show fpgatrain:lib:ft_cores
fusesoc --cores-root . run --target=lint fpgatrain:lib:ft_cores
fusesoc --cores-root . run --target=sim fpgatrain:lib:ft_cores
```

---

## Documentation

- [Python API Reference](docs/python_api.md)
- [RTL Reference (16 Modules + `ft_pkg.vh`)](docs/rtl_reference.md)
- [Architecture](docs/architecture.md)
- [Fixed-Point Specification](docs/fixed_point_spec.md)
- [Benchmarks](docs/benchmarks.md) & [Results](docs/results.md)
- [Reproducibility Guide](docs/reproducibility.md)
- [Verification Strategy](docs/verification.md)
- [Contributing](CONTRIBUTING.md) | [Security](SECURITY.md) | [Changelog](CHANGELOG.md)

---

## Licensing

- **Software & Python Reference (`src/`, `scripts/`, `tests/`, `tb/`):** Apache-2.0 ([`LICENSES/LICENSE-Apache-2.0.txt`](LICENSES/LICENSE-Apache-2.0.txt))
- **Hardware RTL (`rtl/`, `fpgatrain.core`):** CERN-OHL-P-2.0 ([`LICENSES/LICENSE-CERN-OHL-P-2.0.txt`](LICENSES/LICENSE-CERN-OHL-P-2.0.txt))
