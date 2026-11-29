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
