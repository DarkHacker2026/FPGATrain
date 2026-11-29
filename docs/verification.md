# Verification Strategy (Placeholder — Phase 2+)

> **Status:** `PENDING` (`cocotb` + Verilator verification starts in Phase 2).

- **Primary Simulator & Linter:** Verilator (via Docker/OSS CAD Suite locally and GitHub Actions CI).
- **Secondary Compatibility Target:** Icarus Verilog (`iverilog` / `vvp`).
- **Phase 3 Target:** 1,000 bit-exact training steps on a downsized parameterized MNIST network (`64-16-10` or `196-32-10`), plus a shorter `784-64-10` smoke run.
