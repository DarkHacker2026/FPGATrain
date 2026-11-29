# FPGATrain Architecture

FPGATrain is structured around a **single-source-of-truth Python fixed-point reference** paired with **parameterized Verilog-2001 training cores** under `rtl/`.

## 1. Software Architecture (`src/fpgatrain/`)

- `fpgatrain.quant`: `FixedPointConfig`, signed integer two's-complement conversion, round-half-to-even, multiword LFSR stochastic rounding, and saturation.
- `fpgatrain.reference`: Bit-exact integer operators mirroring every RTL module (`mac`, `dense`, `activation`, `loss`, `backward`, `update`), ensuring identical accumulation order and rounding checkpoints.
- `fpgatrain.model`: High-level user layers (`Linear`, `ReLU`, `SoftmaxCrossEntropy`, `MSELoss`, `SGD`, `MLP`, `PrecisionSearch`).
- `fpgatrain.rtl`: Parameter validation and top-level Verilog instantiation/export (`export-verilog`).
- `fpgatrain.verify`: Golden-vector generation and `cocotb`/Verilator test runners.
- `fpgatrain.build`: FuseSoC, Vivado, and Yosys automation drivers.
- `fpgatrain.runtime`: UART/BRAM host protocol (`trainer_client`, `telemetry`).
- `fpgatrain.bench`: Cycle accounting, resource parsing, energy estimation/measurement, and Markdown reporting.
- `fpgatrain.cli`: `fpgatrain` CLI (`train`, `verify`, `build`, `bench`, `export-verilog`).

*(Root `model/` contains only thin re-exports from `fpgatrain`—no duplicate arithmetic logic.)*

## 2. Hardware Architecture (`rtl/`)

All RTL modules use Verilog-2001, `ft_` naming, synchronous active-high `rst`, valid/ready streaming handshakes, and zero vendor-specific primitives:

```text
ft_mlp_trainer
├── ft_train_ctrl        (Training FSM: IDLE->LOAD_INPUT->FORWARD->LOSS->BACKWARD->UPDATE->TELEMETRY->DONE)
├── ft_dense_fwd         (Inferred BRAM weights, P parallel ft_fx_mac lanes, optional bias)
│   └── ft_fx_mac
├── ft_relu              (Forward max(0, x))
├── ft_loss_grad         (Bit-exact MSE; LUT/shift softmax cross-entropy approximation)
│   └── ft_softmax_ce_grad
├── ft_dense_bwd         (Transposed weight read + weight-gradient accumulation, P parallel lanes)
│   └── ft_fx_mac
├── ft_relu_grad         (Backward mask: grad * (x > 0))
├── ft_sgd_update        (Power-of-two shift LR, weight freeze, read-modify-write)
│   └── ft_momentum
├── ft_precision_ctl     (Integer telemetry counters -> dynamic LR/rounding/clip/freeze policy)
├── ft_stoch_round       (Multiword u < r comparator, nearest/stochastic/truncate modes)
│   └── ft_lfsr          (Parameterized maximal-length LFSR)
├── ft_replay_buf        (Optional circular BRAM replay buffer for continual learning)
└── ft_task_gate         (Task/adaptation layer-freeze, LR, replay, and profile controller)
```

## 3. Data & Control Flow per Training Step

1. **LOAD_INPUT:** Host streams input activation vector and target label into layer-0 buffer (`in_valid`/`in_ready`).
2. **FORWARD:** Each dense + ReLU layer streams activations forward while caching intermediate pre/post-ReLU activations in local on-chip buffers for backpropagation.
3. **LOSS:** `ft_loss_grad` computes output error gradient and scalar loss/loss-proxy telemetry.
4. **BACKWARD:** Layers run in reverse order through `ft_relu_grad` and `ft_dense_bwd`, computing activation error gradients and weight gradients.
5. **UPDATE:** `ft_sgd_update` updates weights in place (unless masked by `ft_task_gate`/`ft_precision_ctl`), applying stochastic or nearest rounding via `ft_stoch_round`.
6. **TELEMETRY:** `ft_precision_ctl` aggregates saturation count, gradient magnitude, and loss trend to adjust policy for subsequent steps; optional `ft_replay_buf` stores/samples exemplars.
