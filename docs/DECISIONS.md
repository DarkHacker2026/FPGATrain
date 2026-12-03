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

---

## 2026-11-28 — Phase 1 Decisions

### D-011: Staged Fixed-Point Precision Sweep (Stages A–F)
- **Decision:** Replace an exhaustive 512-candidate cross-product with a documented 6-stage coordinate/refinement search (Stage A width $\to$ Stage B rounding & saturation $\to$ Stage C fraction profile $\to$ Stage D learning-rate shift $\to$ Stage E gradient clipping $\to$ Stage F targeted refinement) on the `10,000` train / `2,000` val / `10,000` test MNIST split (`seed=20261128`).
- **Rationale:** Exhaustively running 512 full pure-Python integer MNIST runs is unnecessary for identifying viable low-precision operating points; staged search isolates each design axis cleanly and remains 100% reproducible without misrepresenting partial search as exhaustive.

### D-012: Explicit MSE One-Hot Target Scaling & Approximate Softmax-CE Labeling
- **Decision:** Standardize MSE as the primary Phase 1 loss using one-hot targets quantized to `(act_width, act_frac)` with saturation (`target_pos = min(1 << act_frac, 2^(act_width-1) - 1)`, `target_neg = 0`). Label `softmax_cross_entropy_grad` explicitly as `APPROXIMATE_LUT`.
- **Rationale:** Ensures exact integer MSE arithmetic without implicit target scaling and prevents approximate Softmax-CE from obscuring bit-exactness guarantees.

### D-013: Isolated Per-Operation LFSR RNG Streams
- **Decision:** Derive independent nonzero LFSR seeds per operation (`forward_layer_k`, `loss`, `backward_layer_k`, `optimizer_layer_k`, `telemetry`) deterministically from `stochastic_seed` using an integer SplitMix64-style derivation, rather than sharing one global LFSR.
- **Rationale:** Prevents variable-length execution in one layer or module from shifting random streams in downstream layers, keeping per-module hardware/software lockstep verification clean.

### D-014: Explicit Separation of Float32 Adam vs. Float32 SGD Baselines
- **Decision:** Evaluate and report `Float32 SGD` (matching hardware optimizer family) and, if needed to reach $\ge 97\%$ test accuracy on the 10k subset, `Float32 Adam` separately in `docs/results.md`, never conflating Adam with fixed-point SGD as if they were the same optimizer.
- **Rationale:** Maintains fair, transparent comparisons between software baselines and fixed-point hardware training.

### D-015: Phase 1 Representative Benchmark Outcome (`TARGET NOT MET` — Honest Diagnosis)
- **Decision:** Record Phase 1 status honestly as `TARGET NOT MET` for the 4-epoch `10,000 / 2,000 / 10,000` split (`seed=20261128`), and select `w16_p1_stochastic_sat1_mom3_lr-7` (`act=(16,10), weight=(16,10), grad=(18,12), accum=(38,20), opt=(22,14), rounding="stochastic", saturation=True, lr_shift=-7, momentum_shift=3`) as the default Phase 1 configuration (`92.72%` test accuracy).
- **Rationale:** Two measured bottlenecks explain the gap: (1) on `10,000` training samples (1/6 of MNIST), even Float32 `784-64-10` caps at `95.06%` (SGD+mom MSE) / `96.66%` (AdamW+Dropout CE), whereas `58,000` training samples reaches `97.81%`; (2) in 4 epochs (`2,500` updates at `bs=16`), fixed-point `w16` with stochastic rounding and shift-momentum reaches `92.72%` (`+2.34 pp` below 10k Float32 SGD MSE), while `FT_ROUND_NEAREST` stalls at `6.76%` (`zero_upd=100.0%`).

### D-016: Phase 1c Tuning Findings (`CONDITIONALLY MET` -> Validation-Only Protocol)
- **Decision:** Record Phase 1c diagnostic definitions (`zero_gradient_fraction`, `below_lsb_update_fraction`, `zero_update_rate`) and Experiments 1–6 in `docs/phase1c_results.md`. Note that `exp6_tshift_1` reached `94.38%` (`test-selected`), while `exp4_mom_1` reached `93.96%` (`val-selected`, `val=94.75%`), requiring a strict pre-registered validation-only confirmation before declaring `TARGET MET`.
- **Rationale:** Prevents post-hoc test-set selection bias.

### D-017: Validation-Only Phase 1c Confirmation (`TARGET MET` — `94.61%`) & Promoted v0.1 Default
- **Decision:** Promote the pre-registered validation-selected configuration (`val_lr-7_ts1_ep10`: `val=94.90%`, single frozen test evaluation **`94.61%`**, **`+0.45 pp`** gap vs. `95.06%` 10k Float32 SGD+momentum MSE) as the FPGATrain v0.1 default in `examples/mnist_mlp/mnist_mlp.yaml`.
- **Exact Bit-Exact Contract Recorded:**
  - `width_profile`: `w16_p1` — `act=(16, 10)`, `weight=(16, 10)`, `grad=(18, 12)`, `accum=(38, 20)`, `optimizer_state=(22, 14)`
  - `rounding="stochastic"`, `saturation=True`, `stochastic_seed=0xA5A5`, `stochastic_lfsr_width=16`
  - `lr_shift=-7`, `momentum_shift=1`, `target_shift=1` (`target_pos=2048` in `Q6.10`), `grad_clip=None`, `batch_size=16`, `epochs=10` (`6250` steps)
  - Weight init: `np.random.Generator(np.random.PCG64(20261128 + idx * 1009)).normal(0, sqrt(2 / in_features))` quantized via `FT_ROUND_NEAREST` to `(16, 10)`, bias = `0`
  - Dataset split: `PCG64(20261128).permutation(60000)` $\to$ `[:10000]` train, `[10000:12000]` val, `t10k[:10000]` test
  - Training-step order: `forward_layer_0 -> relu -> forward_layer_1 -> mse_loss -> mse_loss_grad -> backward_layer_1 -> relu_grad -> backward_layer_0 -> batch_normalize -> optimizer_layer_0 -> optimizer_layer_1`
- **Rationale:** Satisfies the strict validation-only selection protocol and clears the `>= 94.06%` Phase 1c gate (`+0.45 pp` <= `1.00 pp`). Note that the `97%` Float32 baseline remains achievable only on the full 58k training set (`97.81%`), not the 10k subset (`95.06%` SGD / `96.66%` AdamW).

---

## 2026-11-29 — Phase 2 Decisions (RNG Handshake & Width Semantics)

### D-018: Explicit `word_valid`/`word_ready` and `rng_valid`/`rng_ready` Handshake
- **Decision:** Use explicit valid/ready handshakes between `ft_lfsr` (`word_valid`, `word_ready`, registered `rand_out` available at 0 cycles after reset) and `ft_stoch_round` (`rng_valid`, `rng_ready`). Remove overlapping `en` port from `ft_lfsr`.
- **Rationale:** Prevents ambiguity during input/output stalls and multiword RNG collection; a random word is consumed strictly on `rng_valid && rng_ready`.

### D-019: `ft_stoch_round` Width Semantics & Multiword Collection Policy
- **Decision:** Allow `OUT_WIDTH` in `[1, IN_WIDTH]` and `SHIFT` in `[0, IN_WIDTH - 1]`. Rounding removes `SHIFT` fractional bits (`q = floor(x / 2^SHIFT)`), and saturation/wraparound converts the rounded value into `OUT_WIDTH` bits (supporting both natural narrowing `OUT_WIDTH == IN_WIDTH - SHIFT` and range-clipping `OUT_WIDTH < IN_WIDTH - SHIFT`). When `SHIFT > LFSR_WIDTH`, `ft_stoch_round` continues collecting all `ceil(SHIFT / LFSR_WIDTH)` words after accepting an input before accepting the next input.
- **Rationale:** Keeps hardware width conversion uniform across dense, MAC, and SGD modules without losing RNG synchronization under backpressure.

### D-020: Explicit `ft_fx_mac` Saturation, Wraparound & Overflow Flags
- **Decision:** Track `sat_this_add` per addition and `sat_acc_sticky` across accumulations (cleared on `clear_acc && in_valid && in_ready` and after `last && in_valid && in_ready`). Expose `overflow_o` (exact mathematical overflow outside `ACC_WIDTH`) and `saturated_o` (`SATURATE=1 && overflow_o`), alongside `sat_flag` (`sat_this_add || sat_acc_sticky`).
- **Rationale:** Distinguishes wraparound overflow (`SATURATE=0`) from clamping (`SATURATE=1`) while keeping sticky accumulation telemetry exact.

### D-021: `ft_dense_fwd` `busy` Locking, Read/Write Policy, and `P`-Lane Reduction Order
- **Decision:** Assert `busy = 1` from acceptance of the first activation until acceptance of the final output beat; ignore `w_wr_en`, `w_rd_en`, and `b_wr_en` while `busy == 1`. Prohibit simultaneous `w_wr_en && w_rd_en` by protocol (`w_wr_en` takes precedence if asserted). Reduce `P` parallel lane products in strict ascending lane order `0 .. P-1` per tile `t`.
- **Rationale:** Prevents host/controller weight corruption during forward passes and guarantees bit-exact equivalence across `P=1, 2, 4` and Python `dense_forward()` even under intermediate accumulator saturation.

### D-022: `ft_loss_grad` MSE Gradient Convention (`SCALE_2X`), `LOSS_ACC_POLICY`, and Lockstep Handshake
- **Decision:** Parameterize `SCALE_2X` (`1` = true MSE `2*(pred - target)`, `0` = Phase 1 half-MSE `pred - target`), adopt `LOSS_ACC_POLICY = "requantize_each_term"` into `(LOSS_WIDTH, LOSS_FRAC)` with sticky saturation, and require lockstep `pred_valid && target_valid && pred_ready && target_ready` acceptance. Every narrowing conversion uses the module's configured `ROUND_MODE`.
- **Rationale:** Makes true MSE vs. half-MSE explicit across Python and RTL, keeps loss accumulation width parameterized, and prevents pred/target stream skew under independent backpressure.

### D-023: `ft_dense_bwd` Two-Stage Schedule, Separate Saturation Flags, and Simultaneous Write/Read `error_o`
- **Decision:** Execute `ft_dense_bwd` strictly as Stage 1 (`weight_grad` row-major, `P=1`) followed by Stage 2 (`grad_in` ascending `i`, `P` lanes over `o`, `ACC_POLICY = "saturate_each_add"`), starting Stage 1 only after all `IN_DIM` activations and `OUT_DIM` output gradients (with `last_grad_out`) are accepted, and starting Stage 2 only after the final `weight_grad` beat is accepted. Expose separate sticky `weight_grad_sat_flag`, `grad_in_sat_flag`, and `sat_flag` (cleared on `rst` or on the first accepted act/grad transfer starting a new pass). Assert `error_o = 1` for one cycle and ignore both operations if `w_wr_en && w_rd_en` while `!busy` (and ignore both `w_wr_en`/`w_rd_en` with `error_o = 0` while `busy == 1`).
- **Rationale:** Matches Python `dense_backward` bit-for-bit including LFSR consumption order, keeps debug visibility via split saturation flags, and turns unsupported simultaneous memory ops into an explicit 1-cycle hardware error rather than silent corruption. (Known v0.1 limitation: stalled `weight_grad_ready` delays Stage 2.)

### D-024: Shared `ft_pow2_scale` Primitive & Decoupled `ft_momentum` / `ft_sgd_update`
- **Decision:** Introduce `ft_pow2_scale` (`q_out = round(q_in * 2^(SCALE_SHIFT - IN_FRAC + OUT_FRAC))`) as the shared power-of-two scaling primitive instead of misusing `ft_stoch_round` directly for fractional-preserving decay/LR scaling. Keep `ft_momentum` (velocity-only state update: `v_decayed` then `g_scaled`, 2 LFSR words) separate from `ft_sgd_update` (supports both `USE_MOMENTUM=0` plain SGD and `USE_MOMENTUM=1` momentum-aware weight update, 1 LFSR word each), with `freeze=1` bypassing scaling and consuming `0` LFSR words.
- **Rationale:** Preserves exact fractional formats during momentum decay and learning-rate scaling, avoids duplicate rounding/clipping logic, and keeps every narrowing conversion under the module's configured `ROUND_MODE`.

### D-025: `ft_precision_ctl` Unsigned LR-Magnitude Semantics & Independent `task_adapt` Priority
- **Decision:** Represent `lr_shift` as unsigned negative-exponent magnitude (`4..10`, larger = smaller LR) so `[3:0]` covers `[-10..-4]` cleanly. Keep `task_adapt` (`precision_profile`, `replay_enable`, `freeze_mask`) independent of LR adaptation (`lr_shift` with `HYSTERESIS_COOLDOWN`), with `sample_ready = ~rst` and 1-cycle `error` / `policy_changed` pulses.
- **Rationale:** Avoids 4-bit signed overflow for `-9`/`-10` and prevents `task_adapt` from silently suppressing or bypassing LR hysteresis.

### D-026: `ft_replay_buf` Read-First Collision & Accepted-Random-Read LFSR Policy
- **Decision:** Enforce read-first collision semantics on simultaneous write/read, size `ADDR_WIDTH >= $clog2(DEPTH + 1)` (`5` for `DEPTH=16`) so `count` holds `0..DEPTH`, and advance internal `ft_lfsr` exclusively on `rd_req_valid && rd_req_ready && rd_rand == 1` using `(lfsr_word * count) >> LFSR_WIDTH` at `LFSR_WIDTH + ADDR_WIDTH` bits.
- **Rationale:** Guarantees deterministic circular-buffer sampling without division or write-before-read hazards.

### D-027: `ft_task_gate` Binary `task_id[1:0]` Encoding & Single-Acceptance `policy_changed`
- **Decision:** Use binary `task_id[1:0]` (`0..3`) instead of one-hot `NUM_TASKS` bits, clamp `BASE_LR_SHIFT + $signed(lr_offset)` to `[LR_SHIFT_MIN, LR_SHIFT_MAX]`, and tie `policy_changed` to `policy_valid` clearing on `policy_valid && policy_ready`.
- **Rationale:** Eliminates invalid one-hot encodings and ensures `policy_changed` never persists across multiple output acceptances.

### D-028: `ft_train_ctrl` Pure-Scheduler Boundary, Independent `cfg_valid`/`start`, and Loss Replay
- **Decision:** Keep `ft_train_ctrl` strictly arithmetic-free (zero datapath math, zero LFSR control words), separate `cfg_valid && cfg_ready` from `start`, process `BATCH_SIZE > 1` samples sequentially before asserting `done`, store scalar `loss_data` in `ft_replay_buf` (`0` LFSR words on write), and aggregate sticky `fwd_sat_flag`, `bwd_sat_flag` (`loss | bwd | wg`), `opt_sat_flag` (`mom | opt`), `replay_full_flag`, `policy_changed`, and `error` (cleared at next accepted `start`).
- **Rationale:** Cleanly decouples scheduling/arbitration from verified datapath arithmetic and makes `ft_mlp_trainer` integration straightforward.

### D-029: `ft_mlp_trainer` Top-Level Integration, Per-Op LFSR Streams, and Bias/LR Semantics
- **Decision:** Instantiate all 15 verified RTL modules inside `ft_mlp_trainer.v` with isolated per-operation `ft_lfsr` streams (`SEED ^ 0x1111..0x8888`, non-zero fallback `32'h1`). Clamp lane parallelism `P` per layer (`P_FWD0 = min(P, IN_DIM)`, `P_FWD1 = min(P, HIDDEN_DIM)`, `P_BWD0 = min(P, OUT0)`, `P_BWD1 = min(P, OUT_DIM)`). Use separate contiguous weight (`0..TOTAL_W-1`) and bias (`0..TOTAL_B-1`) address spaces; when `USE_BIAS=0`, bias ports remain on the top-level interface and are ignored. Optimizer datapath modules (`ft_momentum`, `ft_sgd_update`) use parameterized `LR_SHIFT` (`-7` default) with `ADAPT_ENABLE=0` default, and `ft_precision_ctl` tracks telemetry and policy outputs.
- **Rationale:** Keeps every submodule bit-identical to its standalone verified contract while eliminating cross-operation LFSR correlation and guaranteeing safe elaboration for `P > dim` and `NUM_LAYERS=1`.

---

## 2026-11-29 — Phase 3 Decisions

### D-030: Phase 3 Part 1 Productization — Public Python API, Dataclasses, and Unified Typer CLI
- **Decision:** Expose a stable, Python-first public API in `src/fpgatrain/api.py` and top-level `fpgatrain` (`FixedPointConfig`, `MLPConfig`, `TrainResult`, `train_mlp`, `evaluate_mlp`, `generate_rtl`, `run_simulation`), defaulting to the promoted v0.1 hardware configuration. Implement the unified command-line interface in `src/fpgatrain/cli.py` (`fpgatrain`) supporting `--version`, `train`, `evaluate`, `generate-rtl`, `simulate`, and `benchmark` using `typer`. All commands validate configuration schemas, support JSON I/O, and operate entirely without FPGA hardware.
- **Rationale:** Establishes a standard package entry point (`pip install -e .` -> `fpgatrain`), keeps Python reference execution bit-exact with hardware while clearly separating it from Verilator simulation, and provides deterministic manifests for generated RTL.

### D-031: Phase 3 Part 2 — Board-Agnostic FuseSoC Core, Host-Address Decoding Fix, and Benchmark Harness
- **Decision:** Update `fpgatrain.core` (`fpgatrain:lib:ft_cores:0.1.0`) to expose all 16 verified RTL modules (`ft_lfsr` .. `ft_mlp_trainer`) and `ft_pkg.vh` with zero board-specific dependencies, keeping Verilator `lint`/`sim` targets and optional generic `synth` target metadata, and emit a matching reproducible `fpgatrain.core` from `generate_rtl()`. In `rtl/ft_mlp_trainer.v`, gate host layer-0 vs. layer-1 write address selection via `generate` on `NUM_LAYERS == 1` so exact power-of-2 single-layer depths (e.g. `4x4=16`) never truncate `[W_ADDR_W-1:0]` to zero or trigger `%Warning-UNSIGNED`. Implement `src/fpgatrain/benchmarks.py` and `scripts/run_benchmarks.py` measuring Python reference runtime, Verilator simulation runtime, cycles per pass/sample/parameter update, simulation throughput, memory footprint, and deterministic bit-exact verification across `NUM_LAYERS in {1, 2}`, `BATCH_SIZE in {1, 2, 4}`, `P in {1, 2, 4}`, `USE_MOMENTUM in {0, 1}`, and `REPLAY_EN in {0, 1}`.
- **Rationale:** Ensures `fusesoc` builds/simulates the library cleanly with Verilator out of the box without FPGA hardware, fixes a latent single-layer power-of-2 host-write address truncation bug discovered during benchmark sweeps, and isolates host wall-clock timing/allocator fields so benchmark JSON remains reproducible.

### D-032: Phase 3 Part 3 — Simulator-First Hardware Runtime Abstraction (`Runtime`, `SimulatedRuntime`)
- **Decision:** Implement `Runtime` ABC and `SimulatedRuntime` in `src/fpgatrain/runtime.py` supporting `backend="python"` (default, wrapping `MlpTrainerRef`) and `backend="verilator"` (persistent interactive `Vft_mlp_trainer` simulation subprocess), while raising `NotImplementedError` for `backend="fpga"` in v0.1.
- **Rationale:** Provides a clean, board-independent host abstraction (`load_weights`, `load_biases`, `train`, `predict`, `reset`, `close`) that preserves deterministic seeds/LFSR ordering and enables fast 1,000+ randomized end-to-end comparisons against Verilator RTL.

### D-033: Reproducible Non-Interactive Vivado Synthesis & Implementation Flow
- **Decision:** Add `scripts/vivado/run_vivado_synth.tcl`, `scripts/vivado/run_vivado_impl.tcl`, and `scripts/vivado/collect_reports.py` targeting `xc7a100tcsg324-1` (configurable) for `small_regression` (`4->4->3`) and `mnist_scale` (`784->128->10`) using a minimal generic `100 MHz` (`10.000 ns`) clock constraint and zero board-specific IP or programming steps.
- **Rationale:** Keeps hardware synthesis reproducible from a clean checkout without requiring a physical board, strictly separates Vivado synthesis/implementation estimates from measured board performance, and never fabricates results when Vivado is absent.

### D-034: 8-Bank Storage Partitioning for Large Weight/Optimizer Arrays
- **Decision:** Partition `w_mem` (`ft_dense_fwd.v`, `ft_dense_bwd.v`) and `w_shadow`, `vw_mem`, `wg0_buf` (`ft_mlp_trainer.v`) into 8 banks (`*_b0..*_b7`) when depth `> 16384` (1 bank when `<= 16384`), gate `rst` `for`-loop clearing to single-bank mode, widen `dp_wg_idx`/`opt_idx` to `max(W_ADDR_W, 16)`, and unify `w_shadow` writes into a single write port.
- **Rationale:** Eliminates Vivado `Synth 8-4556` (>1,000,000-bit single-array elaboration limit) so `mnist_scale` (`784->128->10`) synthesizes cleanly while preserving bit-exact Python/RTL behavior and cycle-accurate interfaces. Note: `mnist_scale` `place_design` still hits `DRC UTLZ-1` on `xc7a100tcsg324-1` because asynchronous-read arrays infer Distributed RAM rather than Block RAM.



## Phase 4 Part 2: Timing Closure & 2-Cycle Pipeline Decision (`d7c4eb1`)

- **Baseline:** `d7c4eb1` (1-cycle synchronous-read schedule, 7:1 weight-bank multiplexer via `TW_BANK_DEPTH = 16384`, `TW_NBANKS = 7`).
- **Results (`xc7a100tcsg324-1`, Vivado v2025.2 estimates, not measured board results):**
  - `small_regression`: meets 100 MHz (`WNS = +0.039 ns`, `TNS = 0.000 ns`, `WHS = +0.050 ns`).
  - `mnist_scale`: `WNS = -4.107 ns` at 100 MHz (`TNS = -18,832.756 ns`, `WHS = +0.068 ns`), characterized at **~70.8 MHz Fmax**. `P = 1` and `135/135` BRAM (`100%` of `xc7a100t`) are the limiting factors; `TW_NBANKS = 1` fails `place_design` (`152/135 RAMB36E1`).
- **2-Cycle Pipeline Attempts:** Three attempts to insert a `w_rd_data_q` / `w_sh_rdata_q` pipeline stage failed bit-exact parity:
  1. RTL-only `w_sh_rdata_q` in `ft_mlp_trainer.v` (unaligned with trainer/tests/Python).
  2. Wide-scope `w_sh_rdata_q` across `ft_dense_fwd.v`, `ft_dense_bwd.v`, and `ft_mlp_trainer.v` (mismatched at `out_idx = 1, 2` on `ST_OUT -> ST_MAC` and in `test_randomized_1000_runtime_comparisons_verilator`).
  3. Contained `w_rd_data_q` inside `ft_dense_fwd.v` (failed at `out_idx = 0` in `ft_mlp_trainer` cocotb because the trainer assumes fixed forward latency).
- **Decision:** Defer the 2-cycle weight-read/MAC schedule as future work; it requires a latency-agnostic trainer FSM (waiting on `done`/`valid`) plus coordinated Python reference and golden-vector updates. Keep the 100 MHz constraint in Vivado reports as the honest unmet target for `mnist_scale` without false paths or multicycle constraints.
