# RTL Reference

All modules in `rtl/` use **Verilog-2001**, the `ft_` prefix, **synchronous active-high `rst`** (never `rst_n`), valid/ready streaming handshakes, and zero vendor-specific primitives.

---

## 1. `rtl/ft_pkg.vh`
Include-guarded (`FT_PKG_VH`) Verilog-2001 header defining:
- `` `define FT_ROUND_NEAREST    0 `` — Round half to even (0 LFSR words)
- `` `define FT_ROUND_STOCHASTIC 1 `` — Multiword `u < r` (`ceil(SHIFT / LFSR_WIDTH)` LFSR words, including `r == 0`)
- `` `define FT_ROUND_TRUNCATE   2 `` — Arithmetic floor / bypass (0 LFSR words)
- `` `define FT_CLOG2(x) ... `` — Compile-time `clog2` macro for Verilog-2001 parameter sizing.

---

## 2. `rtl/ft_lfsr.v`
Parameterized Fibonacci left-shift LFSR with registered output `rand_out` and valid/ready word handshake.

- **Parameters:**
  - `LFSR_WIDTH = 16` — legal: `{8, 12, 16, 24, 32}`
  - `SEED = 32'h0000A5A5` — masked to `LFSR_WIDTH`; falls back to `1` if masked value is `0`
- **Ports:** `clk`, `rst`, `seed_load`, `seed_val[LFSR_WIDTH-1:0]`, `word_valid`, `word_ready`, `rand_out[LFSR_WIDTH-1:0]`
- **Reset & Load:**
  - `rst == 1`: `rand_out <= (SEED != 0) ? SEED : 1`, `word_valid = 0` during reset.
  - `seed_load == 1` (outside reset): loads `seed_val` (or `1` if `0`), no advance on that cycle.
- **Timing:** `word_valid = ~rst`. `rand_out` is a registered output available every cycle after reset (**0-cycle latency** to first word; **1 word/cycle** throughput when `word_ready == 1`). Advances on `word_valid && word_ready` at the rising clock edge.

---

## 3. `rtl/ft_stoch_round.v`
Parameterized fixed-point rounding and range-conversion unit supporting nearest (ties-to-even), stochastic (single/multiword LFSR `u < r`), and truncate modes.

- **Parameters:**
  - `IN_WIDTH = 20` ($\ge 2$)
  - `OUT_WIDTH = 16` ($\ge 1$ and $\le$ `IN_WIDTH`)
  - `SHIFT = 4` ($\ge 0$ and $<$ `IN_WIDTH`)
  - `ROUND_MODE = 1` (`0=NEAREST`, `1=STOCHASTIC`, `2=TRUNCATE`)
  - `SATURATE = 1` (`1=clamp`, `0=two's-complement wrap`)
  - `LFSR_WIDTH = 16` ($\in \{8, 12, 16, 24, 32\}$)
- **Width Semantics:** `SHIFT` removes fractional bits (`q = floor(in_data / 2^SHIFT)`); `OUT_WIDTH` sets destination range (`OUT_WIDTH == IN_WIDTH - SHIFT` is natural narrowing; `OUT_WIDTH < IN_WIDTH - SHIFT` performs rounding followed by range saturation/wrap).
- **RNG Handshake (`rng_valid`, `rng_ready`):**
  - `WORD_COUNT = (ROUND_MODE == 1 && SHIFT > 0) ? ((SHIFT + LFSR_WIDTH - 1) / LFSR_WIDTH) : 0`.
  - Consumes `WORD_COUNT` words strictly on `rng_valid && rng_ready`, **even when `r == 0`**.
  - Word 0 occupies `[LFSR_WIDTH-1:0]`, word 1 occupies `[2*LFSR_WIDTH-1:LFSR_WIDTH]`, etc.; `u = concat[SHIFT-1:0]`.
  - **Multiword stall policy:** Once `in_valid && in_ready` accepts an input, the conversion owns its RNG words and continues collecting all `WORD_COUNT` words before accepting another input.
- **Latency / Throughput:** 1 cycle (1/cycle) for `WORD_COUNT <= 1`; `WORD_COUNT` cycles for multiword stochastic (`SHIFT > LFSR_WIDTH`).

---

## 4. `rtl/ft_fx_mac.v`
Parameterized signed fixed-point multiply-accumulate unit.

- **Parameters:** `A_WIDTH=8`, `A_FRAC=4`, `B_WIDTH=8`, `B_FRAC=4`, `ACC_WIDTH=20`, `ACC_FRAC=8`, `ROUND_MODE=0`, `SATURATE=1`, `LFSR_WIDTH=16`.
- **Alignment:** `PROD_FRAC = A_FRAC + B_FRAC`:
  - `PROD_FRAC < ACC_FRAC`: left-shift/sign-extend (`0` LFSR words).
  - `PROD_FRAC == ACC_FRAC`: sign-extend (`0` LFSR words).
  - `PROD_FRAC > ACC_FRAC`: round via `ROUND_MODE` (`ceil((PROD_FRAC - ACC_FRAC) / LFSR_WIDTH)` words in stochastic mode) before adding.
- **Saturation & Overflow Flags:**
  - `overflow_o`: `1` if exact sum could not be represented in `ACC_WIDTH` (or sticky on `last`).
  - `saturated_o`: `1` iff `SATURATE == 1 && overflow_o == 1` (`0` when `SATURATE == 0`).
  - `sat_flag`: `sat_this_add || sat_acc_sticky` (sticky cleared on `clear_acc && in_valid && in_ready` and after `last && in_valid && in_ready`).
- **Latency / Throughput:** 1 cycle per MAC step when `PROD_FRAC <= ACC_FRAC` (`1 MAC/cycle`); multi-cycle when `PROD_FRAC > ACC_FRAC` requires multiword stochastic rounding.

---

## 5. `rtl/ft_dense_fwd.v`
Parameterized `P`-lane signed fixed-point dense forward layer (`y = W x (+ b)`), without embedded ReLU.

- **Parameters & Constraints:**
  - `IN_DIM >= 1`, `OUT_DIM >= 1`, `1 <= P <= IN_DIM`
  - `ACT_WIDTH >= 2`, `WEIGHT_WIDTH >= 2`, `ACC_WIDTH >= ACT_WIDTH + WEIGHT_WIDTH`, `ACC_FRAC >= 0`
  - `USE_BIAS` (`0` or `1`), `ROUND_MODE` (`0=NEAREST`, `1=STOCHASTIC`, `2=TRUNCATE`), `SATURATE` (`1=clamp`, `0=wraparound`), `LFSR_WIDTH` (`{8, 12, 16, 24, 32}`)
  - Default v0.1 profile: `ACT_WIDTH=16, ACT_FRAC=10, WEIGHT_WIDTH=16, WEIGHT_FRAC=10, ACC_WIDTH=38, ACC_FRAC=20`.
- **Ports:**
  - Clock/reset: `clk`, `rst` (synchronous active-high).
  - Activation stream: `act_valid`, `act_ready`, `act_data[ACT_WIDTH-1:0]`, `clear_acc`, `last_act`.
  - Weight memory: `w_wr_en`, `w_wr_addr`, `w_wr_data[WEIGHT_WIDTH-1:0]`, `w_rd_en`, `w_rd_addr`, `w_rd_data[WEIGHT_WIDTH-1:0]`.
  - Bias memory: `b_wr_en`, `b_wr_addr`, `b_wr_data[WEIGHT_WIDTH-1:0]` (ignored when `USE_BIAS == 0`).
  - RNG handshake: `rng_valid`, `rng_ready`, `lfsr_val[LFSR_WIDTH-1:0]`.
  - Status & output stream: `busy`, `out_valid`, `out_ready`, `out_data[ACT_WIDTH-1:0]`, `sat_flag`.
- **Configuration Locking (`busy`):**
  - `busy = 1` from acceptance of the first activation until the final output beat (`OUT_DIM - 1`) is accepted.
  - While `busy == 1`, `w_wr_en`, `w_rd_en`, and `b_wr_en` are ignored and no new forward pass may start (`act_ready = 0` once `last_act` is accepted).
- **Weight Memory Layout & Timing:**
  - Row-major `W[output][input]`, `addr = output_index * IN_DIM + input_index` (transpose-free).
  - Synchronous writes take effect on the next rising clock edge; `w_rd_en == 1` produces registered `w_rd_data` on the next rising clock edge (for verification/host readback only).
  - Simultaneous `w_wr_en == 1 && w_rd_en == 1` is unsupported and prohibited by protocol (`w_wr_en` takes precedence if asserted together while `!busy`).
- **`clear_acc` & `last_act`:**
  - On an accepted first activation with `clear_acc == 1`, all `OUT_DIM` accumulators initialize to `0` (`USE_BIAS == 0`) or aligned `bias[o]` (`USE_BIAS != 0`). With `clear_acc == 0`, accumulation continues from prior `acc_mem[o]`.
  - `clear_acc` and `last_act` may both be `1` on the same beat only when `IN_DIM == 1`.
- **`P`-Lane Scheduling & Reduction Order:**
  - For each `o = 0 .. OUT_DIM - 1`, tiles `t = 0 .. ceil(IN_DIM / P) - 1` compute `P` products in parallel and reduce in strict ascending lane order `k = 0 -> 1 -> ... -> P - 1` with per-step `saturate_or_wrap`.
  - Inactive tail lanes (`t*P + k >= IN_DIM`) contribute `0`, consume `0` LFSR words, and do not affect saturation.
- **Output Requantization & LFSR Consumption:**
  - When `ACC_FRAC > ACT_FRAC` (`SHIFT = ACC_FRAC - ACT_FRAC`), `ft_stoch_round` rounds by `SHIFT` and saturates/wraps into `ACT_WIDTH` (`sat_flag` includes this conversion). Under v0.1 (`38->16`, `SHIFT=10`, `LFSR_WIDTH=16`), MAC consumes `0` LFSR words and output requantization consumes `1` LFSR word per output neuron (`OUT_DIM` words total per forward pass) in stochastic mode, or `0` words in nearest/truncate mode.
  - When `ACC_FRAC <= ACT_FRAC`, `acc` is left-shifted by `ACT_FRAC - ACC_FRAC` and saturated/wrapped into `ACT_WIDTH`, consuming `0` LFSR words.
- **Latency / Throughput:**
  - After `last_act`, compute requires `OUT_DIM * ceil(IN_DIM / P)` MAC cycles plus `1 + WORD_COUNT` requantization/output-register cycles per output neuron (best-case MAC throughput: one output neuron per `ceil(IN_DIM / P)` cycles plus requantization).

---

## 6. `rtl/ft_relu.v`
Parameterized signed fixed-point ReLU activation with elastic 1-entry output register (`in_ready = !out_valid || out_ready`).

- **Parameters:** `DATA_WIDTH = 16` (`>= 2`), `FRAC_BITS = 10` (interface metadata only; unused in arithmetic).
- **Ports:** `clk`, `rst`, `in_valid`, `in_ready`, `in_data[DATA_WIDTH-1:0]`, `out_valid`, `out_ready`, `out_data[DATA_WIDTH-1:0]`.
- **Semantics:** `out_data = ($signed(in_data) > 0) ? in_data : 0` (exact `0` maps to `0`).
- **Latency / Throughput:** 1-cycle registered latency, `1 element/cycle` steady-state throughput.

---

## 7. `rtl/ft_relu_grad.v`
Parameterized signed fixed-point ReLU backward gradient gate with elastic 1-entry output register (`in_ready = !out_valid || out_ready`).

- **Parameters:** `DATA_WIDTH = 16` (`>= 2`), `FRAC_BITS = 10` (interface metadata only; unused in arithmetic).
- **Ports:** `clk`, `rst`, `in_valid`, `in_ready`, `forward_act[DATA_WIDTH-1:0]`, `grad_in[DATA_WIDTH-1:0]`, `out_valid`, `out_ready`, `grad_out[DATA_WIDTH-1:0]`.
- **Semantics:** `grad_out = ($signed(forward_act) > 0) ? grad_in : 0` (exact `0` maps to `0`).
- **Latency / Throughput:** 1-cycle registered latency, `1 element/cycle` steady-state throughput.

---

## 8. `rtl/ft_loss_grad.v`
Parameterized MSE loss accumulator and per-class gradient generator (`LOSS_ACC_POLICY = "requantize_each_term"`).

- **Parameters:** `NUM_CLASSES=10`, `PRED_WIDTH=16`, `PRED_FRAC=10`, `TARGET_WIDTH=16`, `TARGET_FRAC=10`, `GRAD_WIDTH=16`, `GRAD_FRAC=12`, `LOSS_WIDTH=38`, `LOSS_FRAC=20`, `SCALE_2X=1` (`1` = true MSE `2*(pred-target)`, `0` = half-MSE `pred-target`), `ROUND_MODE=1`, `SATURATE=1`, `LFSR_WIDTH=16`.
- **Lockstep Input Handshake:** A prediction/target pair is accepted iff `pred_valid && target_valid && pred_ready && target_ready` (if either stream stalls, both `pred_ready` and `target_ready` stall). `last_pred` marks the final class beat.
- **Arithmetic & Ordering:**
  1. Align `pred_data` and `target_data` to `ERR_FRAC = max(PRED_FRAC, TARGET_FRAC)` (`error = pred_aligned - target_aligned`).
  2. **Loss path:** `sq = error * error` is requantized via `ft_stoch_round` (when `2*ERR_FRAC > LOSS_FRAC`) or left-shifted to `(LOSS_WIDTH, LOSS_FRAC)` and accumulated into `loss_acc` with `saturate_or_wrap`.
  3. **Gradient path:** `raw_g = (SCALE_2X != 0) ? (error <<< 1) : error` is requantized via `ft_stoch_round` (when `ERR_FRAC > GRAD_FRAC`) or left-shifted/saturated to `(GRAD_WIDTH, GRAD_FRAC)`.
  4. `grad_valid` asserts per class; `loss_valid` asserts only after `last_pred` has been accepted and the final class has been processed, holding `loss_data` stable until `loss_ready`. `sat_flag` is sticky across the entire sequence (reset after `loss_valid && loss_ready` or `rst`).
- **RNG Policy:** Uses `ROUND_MODE` for every narrowing conversion (`ceil(SHIFT / LFSR_WIDTH)` LFSR words when `ROUND_MODE == 1`, `0` words for `NEAREST`/`TRUNCATE`).

---

## 9. `rtl/ft_dense_bwd.v`
Parameterized two-stage dense backward layer computing `weight_grad[o][i] = act[i] * grad_out[o]` (Stage 1, `P=1`) and `grad_in[i] = sum_o W[o][i] * grad_out[o]` (Stage 2, `P` lanes).

- **Parameters & Constraints:** `IN_DIM >= 1`, `OUT_DIM >= 1`, `1 <= P <= OUT_DIM`, `ACT_WIDTH >= 2`, `WEIGHT_WIDTH >= 2`, `GRAD_OUT_WIDTH >= 2`, `GRAD_IN_WIDTH >= 2`, `WEIGHT_GRAD_WIDTH >= 2`, `ACC_WIDTH >= WEIGHT_WIDTH + GRAD_OUT_WIDTH`, `ACC_FRAC >= 0`, `ROUND_MODE`, `SATURATE`, `LFSR_WIDTH`.
- **Ports:** `clk`, `rst`, `act_valid`/`act_ready`/`act_data`, `grad_out_valid`/`grad_out_ready`/`grad_out_data`/`last_grad_out`, `weight_grad_valid`/`weight_grad_ready`/`weight_grad_data`, `grad_in_valid`/`grad_in_ready`/`grad_in_data`, `w_wr_en`/`w_wr_addr`/`w_wr_data`, `w_rd_en`/`w_rd_addr`/`w_rd_data`, `rng_valid`/`rng_ready`/`lfsr_val`, `busy`, `weight_grad_sat_flag`, `grad_in_sat_flag`, `sat_flag`, `error_o`.
- **Two-Stage Schedule & Serialization:**
  - **Stage 1** begins only after all `IN_DIM` activation beats and all `OUT_DIM` output-gradient beats (including `last_grad_out`) are accepted; emits `weight_grad[o][i]` in row-major order (`o = 0..OUT_DIM-1`, `i = 0..IN_DIM-1`) at `P=1`.
  - **Stage 2** begins only after Stage 1 completes and the final `weight_grad` beat is accepted by `weight_grad_ready` (known v0.1 limitation: stalled `weight_grad_ready` delays Stage 2); emits `grad_in[i]` in ascending `i = 0..IN_DIM-1`.
- **Transposed Access, `P` Lanes & Tail Lanes:**
  - Weight memory is row-major `addr = o * IN_DIM + i`; Stage 2 reads `W[0][i], W[1][i], ..., W[OUT_DIM-1][i]`.
  - For each `i`, tiles `t = 0 .. ceil(OUT_DIM/P)-1` process `o = t*P + k` in ascending lane order `k = 0..P-1` with `ACC_POLICY = "saturate_each_add"`. Tail lanes (`t*P + k >= OUT_DIM`) contribute `0`, consume `0` LFSR words, and never saturate.
- **Saturation Flags & `busy` / `error_o`:**
  - `weight_grad_sat_flag`, `grad_in_sat_flag`, and `sat_flag = weight_grad_sat_flag || grad_in_sat_flag` clear on `rst` or on the first accepted activation/gradient transfer starting a new pass, and remain sticky for that pass.
  - `busy = 1` from first accepted activation/gradient beat until the final `grad_in` beat is accepted. While `busy == 1`, `w_wr_en` and `w_rd_en` are ignored and `error_o = 0`. While `!busy`, simultaneous `w_wr_en && w_rd_en` asserts `error_o = 1` for one cycle and performs neither operation.
- **v0.1 Stochastic LFSR Word Count:** `OUT_DIM * IN_DIM` (`weight_grad`) `+ IN_DIM` (`grad_in`) words per backward pass.

---

## 10. `rtl/ft_pow2_scale.v`
Parameterized power-of-two fixed-point scaler computing `q_out = round(q_in * 2^(SCALE_SHIFT - IN_FRAC + OUT_FRAC))` followed by `saturate_or_wrap` into `OUT_WIDTH`.

- **Parameters:** `IN_WIDTH=16`, `IN_FRAC=12`, `OUT_WIDTH=16`, `OUT_FRAC=10`, `SCALE_SHIFT=-7`, `ROUND_MODE=1`, `SATURATE=1`, `LFSR_WIDTH=16`.
- **Behavior:** Sign-extends `in_data` when `OUT_WIDTH > IN_WIDTH` or `|INT_SHIFT| >= IN_WIDTH`, delegates `INT_SHIFT < 0` to `ft_stoch_round` (`ceil(|INT_SHIFT| / LFSR_WIDTH)` LFSR words in stochastic mode), and left-shifts + clamps/wraps when `INT_SHIFT >= 0` (`0` LFSR words).

---

## 11. `rtl/ft_sgd_update.v`
Parameterized weight-update unit supporting plain SGD (`USE_MOMENTUM=0`) and momentum-aware weight updates (`USE_MOMENTUM=1`).

- **Parameters:** `WEIGHT_WIDTH=16`, `WEIGHT_FRAC=10`, `GRAD_WIDTH=16`, `GRAD_FRAC=12`, `OPT_STATE_WIDTH=22`, `OPT_STATE_FRAC=14`, `LR_SHIFT=-7`, `USE_MOMENTUM=0`, `ROUND_MODE=1`, `SATURATE=1`, `LFSR_WIDTH=16`.
- **Update Rule:**
  - `USE_MOMENTUM=0`: `w_step = ft_pow2_scale(grad_in, LR_SHIFT)` (`SHIFT=9` for v0.1 -> `1` LFSR word).
  - `USE_MOMENTUM=1`: `w_step = ft_pow2_scale(momentum_in, 0)` (`SHIFT=4` for v0.1 -> `1` LFSR word).
  - `weight_out = saturate_or_wrap(weight_in - w_step)` at `WEIGHT_WIDTH + 2` intermediate bits (`sat_flag` includes both `w_step` and subtraction saturation).
- **Freeze (`freeze == 1`):** `weight_out = weight_in`, `sat_flag = 0`, `0` LFSR words consumed.

---

## 12. `rtl/ft_momentum.v`
Parameterized shift-based momentum state updater (**updates only `momentum_out`, never weights**).

- **Parameters:** `OPT_STATE_WIDTH=22`, `OPT_STATE_FRAC=14`, `GRAD_WIDTH=16`, `GRAD_FRAC=12`, `LR_SHIFT=-7`, `MOMENTUM_SHIFT=1`, `ROUND_MODE=1`, `SATURATE=1`, `LFSR_WIDTH=16`.
- **Update Rule:**
  1. `v_decayed = ft_pow2_scale(momentum_in, -MOMENTUM_SHIFT)` into `(OPT_STATE_WIDTH + 1, OPT_STATE_FRAC)` (`SHIFT=1` -> `1` LFSR word).
  2. `g_scaled = ft_pow2_scale(grad_in, LR_SHIFT)` into `(OPT_STATE_WIDTH + 1, OPT_STATE_FRAC)` (`SHIFT=5` -> `1` LFSR word).
  3. `momentum_out = saturate_or_wrap(v_decayed + g_scaled)` (`0` LFSR words). Total = `2` LFSR words per non-frozen update (`decay` first, `grad_scale` second).
- **Freeze (`freeze == 1`):** `momentum_out = momentum_in`, `sat_flag = 0`, `0` LFSR words consumed.

---

## 13. `rtl/ft_precision_ctl.v`
Deterministic adaptive-precision telemetry controller (`0` LFSR words consumed, `sample_ready = ~rst`).

- **Parameters:** `NUM_LAYERS=2`, `ADAPT_ENABLE=1`, `BASE_LR_SHIFT=4'd7`, `LR_SHIFT_MIN=4'd4`, `LR_SHIFT_MAX=4'd10`, `BASE_ROUND_MODE=1`, `SAT_HIGH_THRESHOLD=64`, `ZERO_HIGH_THRESHOLD=512`, `LOSS_PATIENCE=3`, `HYSTERESIS_COOLDOWN=2`.
- **Semantics:** `lr_shift` is unsigned negative-exponent magnitude (`larger = smaller LR`). `task_adapt` updates `precision_profile`, `replay_enable`, and `freeze_mask`; LR adaptation updates `lr_shift` independently when `cooldown_cnt == 0`. `error` pulses 1 cycle on `grad_abs_max == 16'hFFFF`; `policy_changed` pulses 1 cycle on real policy change (`0` when `ADAPT_ENABLE=0`).

---

## 14. `rtl/ft_replay_buf.v`
Circular continual-learning replay buffer with explicit address read and deterministic `ft_lfsr` random sampling.

- **Parameters:** `DEPTH=16`, `SAMPLE_WIDTH=16`, `ADDR_WIDTH=5` (`>= $clog2(DEPTH + 1)`), `SEED=32'h0000A5A5`, `LFSR_WIDTH=16`.
- **Semantics:** Read-first collision on simultaneous write/read; full-buffer write overwrites oldest entry (`head_ptr` and `wr_ptr` advance, `count` stays `DEPTH`); `clear=1` resets `count=0`, `head_ptr=0`, `wr_ptr=0`, `empty=1`. `ft_lfsr` advances **only** on `rd_req_valid && rd_req_ready && rd_rand == 1` (`rand_idx = (lfsr_word * count) >> LFSR_WIDTH` at width `LFSR_WIDTH + ADDR_WIDTH`).

---

## 15. `rtl/ft_task_gate.v`
Continual-learning task policy gate with elastic 1-entry output (`cfg_valid`/`cfg_ready` -> `policy_valid`/`policy_ready`).

- **Parameters:** `NUM_LAYERS=2`, `NUM_TASKS=4`, `LR_SHIFT_WIDTH=4`, `BASE_LR_SHIFT=7`, `LR_SHIFT_MIN=4`, `LR_SHIFT_MAX=10`.
- **Semantics:** Binary `task_id[1:0]` (`0`: freeze=0/replay=0; `1`: freeze=0/replay=1; `2,3`: freeze layer 0/replay=1); signed `lr_offset` added to `BASE_LR_SHIFT` and clamped to `[LR_SHIFT_MIN, LR_SHIFT_MAX]`; `policy_changed` asserts on `policy_valid` iff policy differs from prior committed policy and clears on acceptance.

---

## 16. `rtl/ft_train_ctrl.v`
Deterministic 13-stage training pass scheduler (zero datapath arithmetic, `0` LFSR words consumed for control).

- **Parameters:** `NUM_LAYERS=2`, `IN_DIM=4`, `HIDDEN_DIM=4`, `OUT_DIM=3`, `BATCH_SIZE=1`, `ACT_WIDTH=16`, `WEIGHT_WIDTH=16`, `LOSS_WIDTH=16`, `ADDR_WIDTH=6`, `REPLAY_DEPTH=16`, `SAMPLE_WIDTH=16`, `LFSR_WIDTH=16`, `SEED=32'h0000A5A5`.
- **Configuration vs. Start:** `cfg_valid && cfg_ready` updates committed policy via `ft_task_gate` without starting a pass; `start` begins a pass when `!busy` (ignored while `busy == 1`) and clears all sticky status flags (`fwd_sat_flag`, `bwd_sat_flag`, `opt_sat_flag`, `replay_full_flag`, `policy_changed`, `error`).
- **Batching & Replay:** Processes `BATCH_SIZE` samples sequentially (`done` pulses 1 cycle after final sample). Replay writes `loss_data` (`0` LFSR words; sets `replay_full_flag` if full or `!rep_wr_ready`).
- **Weight Map & Memory Lock:** `TOTAL_WEIGHTS = OUT_DIM*IN_DIM` (`NUM_LAYERS==1`) or `HIDDEN_DIM*IN_DIM + OUT_DIM*HIDDEN_DIM` (`NUM_LAYERS>=2`). Host `w_wr_en`/`w_rd_en` are ignored while `busy == 1`; out-of-range or simultaneous `w_wr_en && w_rd_en` while `!busy` pulses `error` and performs neither op.

---

## 17. `rtl/ft_mlp_trainer.v`
Top-level fixed-point stochastic-rounding MLP trainer integrating all 15 verified RTL modules.

- **Parameters:** `NUM_LAYERS=2` (`{1,2}`), `IN_DIM=4`, `HIDDEN_DIM=4`, `OUT_DIM=3`, `P=1`, `BATCH_SIZE=1`, `ACT_WIDTH=16`/`ACT_FRAC=10`, `WEIGHT_WIDTH=16`/`WEIGHT_FRAC=10`, `GRAD_WIDTH=16`/`GRAD_FRAC=12`, `ACC_WIDTH=38`, `ACC_FRAC_FWD=20`, `ACC_FRAC_BWD=22`, `OPT_STATE_WIDTH=22`/`OPT_STATE_FRAC=14`, `LOSS_WIDTH=16`/`LOSS_FRAC=10`, `USE_BIAS=1`, `SCALE_2X=1`, `LR_SHIFT=-7`, `MOMENTUM_SHIFT=1`, `ROUND_MODE=1`, `SATURATE=1`, `ADAPT_ENABLE=0`, `REPLAY_DEPTH=16`, `SAMPLE_WIDTH=16`, `LFSR_WIDTH=16`, `SEED=32'h0000A5A5`.
- **Execution Order (per sample, repeated `BATCH_SIZE` times):** Accept `x` (`IN_DIM` beats) -> Accept `y` (`OUT_DIM` beats) -> Forward layer 0 -> (`NUM_LAYERS==2` ? ReLU0 + Forward layer 1 : skip) -> MSE loss & output gradient -> (`NUM_LAYERS==2` ? Backward layer 1 + ReLU grad 0 : skip) -> Backward layer 0 -> Momentum update (if `use_momentum`) -> SGD/momentum weight+bias update -> Replay write (`loss_data`) -> Precision-policy telemetry update -> `done` for 1 cycle after final sample.
- **Contiguous Weight & Bias Maps:** Weights: layer 0 `W0[o][i]` at `o*IN_DIM + i` (`0..OUT0*IN_DIM-1`), layer 1 (`NUM_LAYERS==2`) `W1[o][i]` at `HIDDEN_DIM*IN_DIM + o*HIDDEN_DIM + i`. Biases (`USE_BIAS==1`): layer 0 `b0[o]` at `o` (`0..OUT0-1`), layer 1 (`NUM_LAYERS==2`) `b1[o]` at `HIDDEN_DIM + o`. Host writes/reads are locked while `busy == 1`; simultaneous wr+rd or out-of-range addresses assert `error`.
- **Isolated LFSR Streams:** Eight `ft_lfsr` instances seeded with `SEED ^ 0x1111..0x8888` for `fwd0`, `fwd1`, `loss`, `bwd1`, `bwd0`, `mom`, `sgd`, and `rep`.
