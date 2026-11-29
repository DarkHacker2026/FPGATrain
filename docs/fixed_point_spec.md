# FPGATrain Fixed-Point & Stochastic-Rounding Specification

> **Status:** Canonical Phase 0 Specification (v0.1.0). All Phase 1 Python reference code and Phase 2+ Verilog-2001 RTL must implement this specification identically with zero deviations.

---

## 1. Core Numeric Representation

All fixed-point values in FPGATrain are **signed two's-complement integers** unless explicitly documented otherwise (for example, unsigned bitmasks, cycle counters, or LFSR outputs).

A signed fixed-point format $(W, F)$ consists of:
- Total bit width $W \ge 2$ (including 1 sign bit).
- Fractional bit count $F \ge 0$ (may satisfy $F > W$ for small fractional magnitudes such as learning rates or gradients, or $0 \le F < W$).
- Stored integer $q \in [-2^{W-1},\; 2^{W-1} - 1]$.
- Real-valued interpretation:
  $$v = q \cdot 2^{-F}$$

No implicit precision conversions are permitted anywhere in Python or RTL. Every tensor, register, and wire conversion must explicitly specify input $(W_{\text{in}}, F_{\text{in}})$, output $(W_{\text{out}}, F_{\text{out}})$, `ROUND_MODE`, and `SATURATE`.

---

## 2. `FixedPointConfig` Schema

The canonical configuration object lives in `src/fpgatrain/quant/fixed_point.py` (Phase 1):

```python
@dataclass(frozen=True)
class FixedPointConfig:
    act_width: int
    act_frac: int

    weight_width: int
    weight_frac: int

    grad_width: int
    grad_frac: int

    accum_width: int
    accum_frac: int

    optimizer_state_width: int
    optimizer_state_frac: int

    rounding: Literal["nearest", "stochastic"]
    saturation: bool

    stochastic_seed: int
    stochastic_lfsr_width: int
```

### Parameter Constraints
- `act_width`, `weight_width`, `grad_width`, `accum_width`, `optimizer_state_width` $\ge 2$.
- `accum_width >= act_width + weight_width` is recommended to prevent silent intermediate overflow during inner products.
- `stochastic_lfsr_width` $\in \{8, 12, 16, 24, 32\}$ (default `16`).
- `stochastic_seed` must be nonzero modulo $2^{\text{stochastic\_lfsr\_width}}$; if `0` is passed at reset/init, hardware and Python both fall back deterministically to `1`.

---

## 3. Arithmetic Rules

### 3.1 Addition & Subtraction
Before adding two operands $(W_a, F_a)$ and $(W_b, F_b)$, both operands must share the same fractional point $F_{\text{sum}}$ via explicit alignment shifts. Sum overflow is handled by explicit `SATURATE` clamping to $[-2^{W_{\text{out}}-1}, 2^{W_{\text{out}}-1}-1]$ or two's-complement wraparound (`SATURATE=0`).

### 3.2 Multiplication
Given signed $a$ of format $(W_a, F_a)$ and signed $b$ of format $(W_b, F_b)$:
- Exact product width: $W_p = W_a + W_b$.
- Exact fractional bits: $F_p = F_a + F_b$.
- Exact signed integer product: $p = a \cdot b \in [-2^{W_a+W_b-2},\; 2^{W_a+W_b-2} + 2^{W_a+W_b-1}]$ (bounded inside signed $W_a + W_b$ bits).

### 3.3 Accumulation (`ft_fx_mac`)
- Product $p$ is aligned to `ACC_FRAC` via $\Delta = F_{\text{acc}} - (F_a + F_b)$:
  - If $\Delta > 0$: arithmetic left shift $p \ll \Delta$.
  - If $\Delta = 0$: direct sign-extension to `ACC_WIDTH` (or wider pre-clamp sum width `max(ACC_WIDTH, W_p) + 1`).
  - If $\Delta < 0$: explicit rounding right-shift by $s = -\Delta$ using the configured `ROUND_MODE` before accumulation.
- Accumulation proceeds sequentially in deterministic row-major order (or fixed $P$-lane tree reduction where lane order is mirrored identically between Python and RTL).
- Overflow policy at each accumulation step:
  - `SATURATE=1`: clamp accumulator to $[-2^{\text{ACC\_WIDTH}-1},\; 2^{\text{ACC\_WIDTH}-1} - 1]$ and assert `sat_flag`.
  - `SATURATE=0`: wrap modulo $2^{\text{ACC\_WIDTH}}$ (signed two's-complement).

---

## 4. Rounding Modes & Exact Mathematical Rules

Let signed integer $x$ be shifted right by $s = F_{\text{in}} - F_{\text{out}} > 0$ bits.
Define the **arithmetic floor** quotient and unsigned residual:

```text
q = arithmetic_floor(x / 2^s)    # floor toward -infinity (Python: x >> s; Verilog: $signed(x) >>> s)
r = x - q * 2^s                  # unsigned s-bit residual in [0, 2^s - 1] (Verilog: x[s-1:0])
```

*(Note: When $s \le 0$, no rounding occurs: `rounded = x << (-s)`, consuming 0 LFSR words.)*

### 4.1 `ROUND_MODE = 0` (`FT_ROUND_NEAREST`: Round Half to Even)
FPGATrain standardizes strictly on **round-half-to-even** (banker's rounding):

```text
if 2 * r < 2^s:
    rounded = q
elif 2 * r > 2^s:
    rounded = q + 1
else:  # exact tie: 2 * r == 2^s
    rounded = q if (q % 2 == 0) else q + 1
```

Because `q` is the **arithmetic floor** (not truncation toward zero), this formula is exact for both positive and negative numbers.
- **Forbidden shortcut:** Do **not** implement nearest rounding as `(x + (1 << (s - 1))) >>> s`; that expression implements round-half-up (ties toward $+\infty$), which violates this specification.
- **LFSR consumption:** Consumes **zero** LFSR words.

### 4.2 `ROUND_MODE = 2` (`FT_ROUND_TRUNCATE`: Floor / Bypass Mode)
Used for deterministic debugging and bypass verification:

```text
rounded = q
```

- **LFSR consumption:** Consumes **zero** LFSR words.

### 4.3 `ROUND_MODE = 1` (`FT_ROUND_STOCHASTIC`: Multiword LFSR `u < r`)
Stochastic rounding compares an $s$-bit unsigned random word $u \in [0, 2^s - 1]$ against the $s$-bit unsigned residual $r \in [0, 2^s - 1]$:

```text
word_count = ceil(s / LFSR_WIDTH)
u = concatenation of word_count successive LFSR words
    - first LFSR word occupies the least-significant bits
    - second LFSR word occupies the next higher bits, etc.
    - use only the lowest s bits of the concatenation: u = concat[s-1:0]

if u < r:
    rounded = q + 1
else:
    rounded = q
```

This yields rounding-up probability:

$$P(\text{round up}) = \frac{r}{2^s} \quad \text{for } r \in [0, 2^s).$$

#### Directed Verification Example (`x = -13, s = 2`)
For $x = -13$ and $s = 2$ ($2^s = 4$):
- $q = \lfloor -13 / 4 \rfloor = -4$
- $r = -13 - (-4) \cdot 4 = 3$
- Outcomes for $u \in \{0, 1, 2, 3\}$:
  - `u = 0` $\implies u < r \implies$ `-3`
  - `u = 1` $\implies u < r \implies$ `-3`
  - `u = 2` $\implies u < r \implies$ `-3`
  - `u = 3` $\implies u \ge r \implies$ `-4`

This exact vector (`x = -13, s = 2`) is a mandatory directed test in both Python and RTL.

---

## 5. LFSR Architecture & Consumption Policy (`ft_lfsr`)

- **Structure:** Parameterized Fibonacci or Galois LFSR of width `LFSR_WIDTH` $\in \{8, 12, 16, 24, 32\}$ with a verified primitive polynomial (checked by `scripts/check_lfsr_polynomial.py`).
- **Default primitive polynomials (maximal period $2^W - 1$):**
  - `W = 8`: $x^8 + x^6 + x^5 + x^4 + 1$
  - `W = 12`: $x^{12} + x^6 + x^4 + x + 1$
  - `W = 16`: $x^{16} + x^{14} + x^{13} + x^{11} + 1$ (default `SEED = 16'hA5A5`)
  - `W = 24`: $x^{24} + x^{23} + x^{22} + x^{17} + 1$
  - `W = 32`: $x^{32} + x^{22} + x^2 + x + 1$
- **Strict LFSR Consumption Contract:**
  1. **Nearest rounding (`FT_ROUND_NEAREST`):** consumes **0** LFSR words.
  2. **Truncate/bypass mode (`FT_ROUND_TRUNCATE`):** consumes **0** LFSR words.
  3. **Stochastic rounding (`FT_ROUND_STOCHASTIC`):** consumes **exactly `ceil(SHIFT / LFSR_WIDTH)`** LFSR words per valid rounding event, **including when the residual `r == 0`**.
  4. **Forbidden advances:** Never advance the LFSR during synchronous reset (`rst == 1`), pipeline stalls (`!(in_valid && in_ready)`), invalid transfers, or non-stochastic conversions.
  5. Note: Do not assume a sliced field from an LFSR state avoids zero; bit-exact Python/RTL sequence equivalence is guaranteed by identical polynomial, seed, shift direction, and consumption order.

---

## 6. Saturation & Overflow Policy

After rounding (`rounded` computed), apply output range handling for `(W_out, F_out)`:
- Let $q_{\min} = -2^{W_{\text{out}}-1}$ and $q_{\max} = 2^{W_{\text{out}}-1} - 1$.
- If `SATURATE == 1`:
  - If `rounded > q_max`: `out = q_max`, `sat_flag = 1`.
  - Else if `rounded < q_min`: `out = q_min`, `sat_flag = 1`.
  - Else: `out = rounded`, `sat_flag = 0`.
- If `SATURATE == 0`:
  - `out` wraps to signed $W_{\text{out}}$-bit two's-complement (`(rounded + 2^(W_out-1)) mod 2^W_out - 2^(W_out-1)`).

Saturation always occurs **after** rounding so that rounding a value near `q_max` (e.g., `q_max` with residual $> 0$ rounding to `q_max + 1`) clamps cleanly back to `q_max` rather than wrapping to `q_min`.

---

## 7. RTL Reset & Handshake Conventions

- **Rounding & Width Semantics (`ft_stoch_round`):**
  - `IN_WIDTH >= 2`, `1 <= OUT_WIDTH <= IN_WIDTH`, `0 <= SHIFT < IN_WIDTH`.
  - `SHIFT` controls fractional bits removed; `OUT_WIDTH` controls destination integer range (`OUT_WIDTH < IN_WIDTH - SHIFT` performs rounding followed by range saturation/wrap).
- **LFSR Handshake (`ft_lfsr` <-> `ft_stoch_round`):**
  - `ft_lfsr` exposes registered `rand_out`, `word_valid` (`~rst`), and `word_ready`. It advances on `word_valid && word_ready`, resets to `SEED` (or `1` if `0`), and loads `seed_val` (or `1` if `0`) on `seed_load` without advancing.
  - `ft_stoch_round` exposes `rng_valid` / `rng_ready` and consumes `WORD_COUNT = ceil(SHIFT / LFSR_WIDTH)` words on `rng_valid && rng_ready` (including when `r == 0`). Once an input is accepted, it continues collecting all `WORD_COUNT` words before accepting the next input.
- **Reset:** Synchronous active-high `rst` everywhere in `rtl/`. **Never use `rst_n` in `rtl/`.** Board wrappers in `examples/` may invert an external active-low reset pin before feeding `rst` into `rtl/` cores.
- **Streaming interfaces:** Valid/ready handshake (`in_valid`/`in_ready`, `out_valid`/`out_ready`) where data transfers occur strictly on `valid && ready`.
- **Verification & Benchmark Rules:**
  - Verilator is the primary verification simulator and linter; Icarus Verilog is optional secondary support.
  - Phase 1 representative accuracy benchmarks must use $\ge 10{,}000$ MNIST training images and all $10{,}000$ MNIST test images. No result may be labeled `TARGET MET` unless obtained on that representative benchmark.
  - Phase 3 end-to-end 1,000-step bit-exact RTL simulation uses a downsized parameterized MNIST network (`64-16-10` or `196-32-10`), paired with a shorter `784-64-10` scalability smoke run.

---

## 8. MSE Target Representation & Per-Operation RNG Streams

### 8.1 MSE Target Scaling (10-Class Classification)
- Primary Phase 1 loss is **MSE** (`mse_loss`, `mse_loss_grad`). Softmax cross-entropy (`softmax_cross_entropy_grad`) is optional and explicitly labeled `APPROXIMATE_LUT`.
- For 10-class classification, targets are one-hot vectors quantized into the activation fixed-point format `(act_width, act_frac)`:
  - Positive class target: normalized `1.0` quantized with saturation to `(act_width, act_frac)`, i.e., `min(1 << act_frac, (1 << (act_width - 1)) - 1)`.
  - Negative class targets: `0`.
- Loss and loss gradient are computed strictly in integer fixed-point arithmetic (`diff = pred - target` in activation format, aligned/scaled to gradient format).
- **MSE vs. Half-MSE Convention (`SCALE_2X`):**
  - **True MSE (`SCALE_2X = 1`):** `loss = sum_c (pred_c - target_c)^2`, `grad_c = 2 * (pred_c - target_c)`.
  - **Half-MSE (`SCALE_2X = 0`, Phase 1 software convention):** `loss = 0.5 * sum_c (pred_c - target_c)^2` (with `mse_loss` reporting unhalved squared sum), `grad_c = pred_c - target_c` (factor of `2` absorbed into `lr_shift`).
  - **Loss Accumulator Policy:** `LOSS_ACC_POLICY = "requantize_each_term"` — each `error^2` term is requantized to `(LOSS_WIDTH, LOSS_FRAC)` before saturating/wrapping accumulation, with sticky saturation reported on `loss_valid`.

### 8.2 Isolated Per-Operation RNG Streams
- A single shared LFSR must **not** be used across operations because differing iteration counts or early zeros would couple unrelated layers.
- Instead, deterministic per-operation LFSR instances are derived from `root_seed` via an integer split-seed hash:
  - `forward_layer_0`, `forward_layer_1`, ..., `forward_layer_N`
  - `loss`
  - `backward_layer_N`, ..., `backward_layer_0`
  - `optimizer_layer_0`, ..., `optimizer_layer_N`
  - `telemetry`
- Each stream holds an independent `LFSR_WIDTH`-bit nonzero state and advances solely according to the strict LFSR consumption contract in Section 5.

---

## 9. `ft_dense_fwd` Tile/Lane Reduction & Forward RNG Contract
- For any lane parallelism `P >= 1`, `ft_dense_fwd` processes each output neuron in tiles `t = 0 .. ceil(IN_DIM / P) - 1` and reduces lanes `0 -> 1 -> ... -> P - 1` in strict ascending input index order, matching `fpgatrain.reference.dense_forward` bit-for-bit even when intermediate accumulator saturation occurs.
- Under the promoted v0.1 profile (`ACT_WIDTH=16, ACT_FRAC=10, WEIGHT_WIDTH=16, WEIGHT_FRAC=10, ACC_WIDTH=38, ACC_FRAC=20`), `ACT_FRAC + WEIGHT_FRAC == ACC_FRAC` (`SHIFT=0`), so the MAC datapath consumes `0` LFSR words; stochastic output requantization (`SHIFT=10`, `LFSR_WIDTH=16`) consumes `1` LFSR word per output neuron (`OUT_DIM` words per forward pass).

---

## 10. `ft_dense_bwd` Two-Stage Schedule & Backward RNG Contract
- **Stage 1 (`weight_grad`, `P=1`):** Emits `weight_grad[o][i] = requantize(act[i] * grad_out[o])` in strict row-major order (`o = 0 .. OUT_DIM-1`, `i = 0 .. IN_DIM-1`), consuming `ceil((ACT_FRAC + GRAD_OUT_FRAC - WEIGHT_GRAD_FRAC) / LFSR_WIDTH)` LFSR words per element when `ROUND_MODE == 1`.
- **Stage 2 (`grad_in`, parameterized `P`):** Begins only after Stage 1 completes and the final `weight_grad` beat is accepted. For each `i = 0 .. IN_DIM-1`, accesses `W[o][i]` (`addr = o * IN_DIM + i`) in `P`-lane tiles reducing in ascending `o` order with `ACC_POLICY = "saturate_each_add"`, then requantizes `acc` to `(GRAD_IN_WIDTH, GRAD_IN_FRAC)`.
- **Total v0.1 stochastic LFSR words per backward pass:** `OUT_DIM * IN_DIM` (`weight_grad`, `SHIFT=10`) `+ IN_DIM` (`grad_in`, `SHIFT=10`), with `0` MAC LFSR words (`WEIGHT_FRAC + GRAD_OUT_FRAC == 22 == ACC_FRAC`) and `0` words on inactive tail lanes (`t*P + k >= OUT_DIM`).

---

## 11. Optimizer Scaling & Update RNG Contract (`ft_pow2_scale`, `ft_sgd_update`, `ft_momentum`)
- **`ft_pow2_scale`:** Computes `q_out = round(q_in * 2^(SCALE_SHIFT - IN_FRAC + OUT_FRAC))` with explicit source/destination formats and `ROUND_MODE` / `SATURATE`. Narrowing shifts (`INT_SHIFT < 0`) consume `ceil(|INT_SHIFT| / LFSR_WIDTH)` LFSR words in stochastic mode; non-narrowing shifts (`INT_SHIFT >= 0`) and `NEAREST`/`TRUNCATE` modes consume `0` words.
- **Plain SGD (`ft_sgd_update`, `USE_MOMENTUM=0`):** `w_step = ft_pow2_scale(grad_in, LR_SHIFT)`, `weight_out = saturate_or_wrap(weight_in - w_step)` (`SHIFT=9` for v0.1 -> **1 LFSR word** per non-frozen update).
- **Momentum State Update (`ft_momentum`, velocity only):**
  1. `v_decayed = ft_pow2_scale(momentum_in, -MOMENTUM_SHIFT)` (`SHIFT=1` -> **1 LFSR word**)
  2. `g_scaled = ft_pow2_scale(grad_in, LR_SHIFT)` (`SHIFT=5` -> **1 LFSR word**)
  3. `momentum_out = saturate_or_wrap(v_decayed + g_scaled)` (`0` LFSR words). Total = **2 LFSR words** per non-frozen update (`decay` word first, `grad_scale` word second).
- **Momentum-Aware Weight Update (`ft_sgd_update`, `USE_MOMENTUM=1`):** `w_step = ft_pow2_scale(momentum_in, 0)`, `weight_out = saturate_or_wrap(weight_in - w_step)` (`SHIFT=4` -> **1 LFSR word** per non-frozen update).
- **Freeze (`freeze == 1`):** Output passes `weight_in` / `momentum_in` unchanged, `sat_flag = 0`, and **0 LFSR words** are consumed.

---

## 12. Control & Continual-Learning Primitives (`ft_precision_ctl`, `ft_replay_buf`, `ft_task_gate`)
- **`lr_shift` Magnitude Semantics:** `lr_shift` represents the unsigned negative-exponent magnitude (`7` $\to 2^{-7}$, `10` $\to 2^{-10}$, `4` $\to 2^{-4}$): larger `lr_shift` magnitude means smaller learning rate, smaller `lr_shift` magnitude means larger learning rate.
- **`ft_precision_ctl`:** Consumes `0` LFSR words (`sample_ready = ~rst`). `task_adapt` independently controls `precision_profile`, `replay_enable`, and `freeze_mask`, while LR adaptation independently updates `lr_shift` subject to `HYSTERESIS_COOLDOWN`. `error` is a 1-cycle pulse on `grad_abs_max == 16'hFFFF`; `policy_changed` is a 1-cycle pulse on an actual policy change (always `0` when `ADAPT_ENABLE=0`).
- **`ft_replay_buf`:** Uses read-first collision semantics on simultaneous write and read. Internal `ft_lfsr` advances **only** on accepted random reads (`rd_req_valid && rd_req_ready && rd_rand == 1`), computing `rand_idx = (lfsr_word * count) >> LFSR_WIDTH` at `LFSR_WIDTH + ADDR_WIDTH` bits. Explicit reads, rejected reads, and writes consume `0` LFSR words.
- **`ft_task_gate`:** Uses binary-encoded `task_id[1:0]` (`0..3`), signed `lr_offset` clamped to `[LR_SHIFT_MIN, LR_SHIFT_MAX]`, and a 1-cycle `policy_changed` pulse tied to `policy_valid` acceptance.

---

## 13. `ft_train_ctrl` Stage Order & Stage-Ordered LFSR Accounting
- **13-Stage Schedule (per batch sample):** `CFG (independent) -> LOAD_X -> LOAD_Y -> FWD -> EMIT_PRED -> LOSS -> BWD -> WG -> MOM (if use_momentum) -> OPT -> REPLAY (loss_data, 0 LFSR words) -> POLICY -> DONE (after final sample)`.
- **`ft_train_ctrl` LFSR Consumption:** Consumes `0` LFSR words for control decisions. Datapath/replay LFSR consumption follows strict stage order (`forward -> loss -> backward -> weight gradient -> momentum [2 words/element] -> optimizer [1 word/element] -> replay write [0 words]`).

---

## 14. `ft_mlp_trainer` Top-Level Format & Isolated LFSR Streams
- **Fixed-Point Formats:** `ACT` (`Q6.10`, 16b), `WEIGHT` (`Q6.10`, 16b), `GRAD` (`Q4.12`, 16b), `ACC_FWD` (`Q18.20`, 38b), `ACC_BWD` (`Q16.22`, 38b), `OPT_STATE` (`Q8.14`, 22b), `LOSS` (`Q6.10`, 16b).
- **Per-Operation LFSR Seeds:** Derived deterministically from `SEED` with bit-XOR offsets `0x1111` (`fwd0`), `0x2222` (`fwd1`), `0x3333` (`loss`), `0x4444` (`bwd1`), `0x5555` (`bwd0`), `0x6666` (`mom`), `0x7777` (`sgd`), and `0x8888` (`rep`), masked to `LFSR_WIDTH` bits with non-zero fallback `1`. Each stream advances strictly on its own accepted stochastic rounding or random replay-read events.
