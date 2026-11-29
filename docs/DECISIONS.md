# FPGATrain Architectural & Engineering Decisions (`DECISIONS.md`)

All significant architecture, numerical, API, licensing, verification, and tooling decisions are recorded here with dated rationales.

---

## 2026-11-28 — Phase 0 Decisions

### D-001: Dual-License Structure (Apache-2.0 + CERN-OHL-P-2.0)
- **Decision:** License Python source, scripts, tests, testbenches, docs, and runtime under `Apache-2.0`; license Verilog RTL, board constraints, and hardware design files under `CERN-OHL-P-2.0` (permissive).
- **Rationale:** Software ecosystems expect permissive OSI-approved licenses (`Apache-2.0`), while hardware-specific open licenses (`CERN-OHL-P-2.0`) clearly govern HDL reuse, derivatives, and attribution without copyleft friction.

### D-002: Synchronous Active-High `rst` Everywhere in `rtl/`
- **Decision:** All synthesizable modules in `rtl/` use synchronous active-high `rst`. Active-low `rst_n` is prohibited inside `rtl/`. Board-level wrappers in `examples/` (e.g., `examples/arty_a7_uart/top.v`) may invert an active-low board button reset before driving `rst`.
- **Rationale:** Keeps reset polarity uniform across every core, avoids mixed active-high/active-low adapter bugs, and aligns with Xilinx 7-series synchronous reset best practices (eliminating async reset recovery paths in DSP/BRAM inferences).

### D-003: Nearest Rounding Standardized as Round-Half-to-Even (`FT_ROUND_NEAREST`)
- **Decision:** `FT_ROUND_NEAREST` implements exact **round-half-to-even** using arithmetic floor `q = floor(x / 2^s)` and `r = x - q * 2^s` (`2*r < 2^s -> q`, `2*r > 2^s -> q+1`, `2*r == 2^s -> q if even else q+1`). The naive `(x + (1 << (s - 1))) >>> s` shortcut (round-half-up) is explicitly prohibited.
- **Rationale:** Eliminates positive-bias drift on exact `0.5` ties over thousands of gradient accumulation and SGD update steps while maintaining exact Python/RTL equivalence across positive and negative numbers.

### D-004: Multiword Stochastic Rounding (`u < r`) and Strict LFSR Consumption
- **Decision:** `FT_ROUND_STOCHASTIC` uses `u < r` (`rounded = q + 1 if u < r else q`). When `SHIFT > LFSR_WIDTH`, `u` is formed by concatenating `word_count = ceil(SHIFT / LFSR_WIDTH)` successive LFSR words (first word in LSBs, subsequent words in higher bits, sliced to lowest `SHIFT` bits). Zero-padding `u` is prohibited. Every stochastic conversion consumes `ceil(SHIFT / LFSR_WIDTH)` LFSR words—including when `r == 0`—while `FT_ROUND_NEAREST` and `FT_ROUND_TRUNCATE` consume zero words. The LFSR never advances during reset or handshake stalls (`!(in_valid && in_ready)`).
- **Rationale:** Prevents entropy deficiency when `SHIFT > LFSR_WIDTH` and ensures constant-rate, deterministic PRNG consumption independent of data values (`r == 0`) or pipeline backpressure, guaranteeing lockstep Python/RTL synchronization.

### D-005: Canonical Python Numerics in `src/fpgatrain/` Only
- **Decision:** All canonical numerical, quantization, reference, RTL-generation, verification, build, runtime, and CLI code lives under `src/fpgatrain/`. Root-level `model/` will either contain thin re-export wrappers from `fpgatrain` or be omitted to prevent duplicate implementations.
- **Rationale:** A single implementation of each numerical operation prevents silent divergence between research scripts and the verified package reference.

### D-006: Verilator as Primary Verification Simulator & Linter
- **Decision:** Verilator (locally via Docker or OSS CAD Suite, and authoritatively in GitHub Actions CI) is the primary RTL simulator and linter (`--lint-only -Wall`). Icarus Verilog (`iverilog`) is supported as a secondary compatibility target only, not the verification source of truth.
- **Rationale:** Verilator enforces strict Verilog-2001 lint cleanliness, catches width/latch/sensitivity bugs early, and scales to multi-million-cycle training simulations.

### D-007: Representative Python Benchmark Scope (Phase 1) & `TARGET MET` Policy
- **Decision:** Phase 1 accuracy benchmarks and precision sweeps must train on at least `10,000` MNIST training images and evaluate on all `10,000` MNIST test images. No result may be labeled `TARGET MET` unless it comes from this representative benchmark (never a 10/20-sample smoke subset).
- **Rationale:** Tiny subsets cannot distinguish genuine low-precision convergence behavior (or stochastic rounding benefits) from memorization or noise.

### D-008: Phase 3 End-to-End RTL Verification Scale
- **Decision:** Phase 3 will run the full `1,000`-step bit-exact `cocotb`/Verilator verification on a downsized parameterized MNIST network (such as `64-16-10` or `196-32-10`), complemented by a shorter full-size `784-64-10` scalability smoke test.
- **Rationale:** Keeps 1,000-step full-datapath RTL simulation fast and repeatable in CI while still exercising the full `784-64-10` topology parameters in RTL.

### D-009: Honest Reporting of Unavailable Vivado / Board Hardware
- **Decision:** In Phase 4 and Phase 6, Arty A7 RTL (`examples/arty_a7_uart/top.v`, `constraints.xdc`), FuseSoC manifests, and UART host runtime will be built and simulated/tested cleanly; any Vivado synthesis, timing, resource, or board power metrics not run on actual Vivado/board hardware will be explicitly marked `NOT MEASURED` or `PENDING`.
- **Rationale:** Upheld by the non-negotiable zero-fabrication rule: estimated, simulated, and board-measured data must never be conflated.

### D-010: Single `examples/arty_a7_uart/README.md`
- **Decision:** Create a single `examples/arty_a7_uart/README.md` (resolving a duplicate listing in the specification tree).
- **Rationale:** Filesystems cannot hold two identical filenames in one directory.
