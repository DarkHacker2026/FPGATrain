# Related Work & Positioning

## Novelty Statement

FPGATrain is an open-source, Python-first framework and reusable Verilog library for bit-exact, low-precision on-chip neural-network training and continual adaptation. Unlike inference-oriented FPGA deployment flows, it implements the complete training datapath—forward propagation, backpropagation, loss gradients, and optimizer updates—in parameterized Verilog with a bit-exact Python reference. Its hardware-supported stochastic rounding, configurable fixed-point policies, precision controller, and continual-learning primitives enable reproducible accuracy, resource, timing, and energy studies on small FPGA devices.

FPGATrain does **not** claim to be the first FPGA neural-network training accelerator, the first low-precision FPGA training system, or the first continual-learning FPGA architecture. Prior academic and open-source efforts exist across each dimension. FPGATrain differentiates itself as a **reusable, FuseSoC-packaged, `cocotb`-verified, Python-first training toolkit** where bit-exact software/hardware equivalence is an automated verification contract.

## Comparison Table

| Work | Training support | Hardware description | Verification | Precision | Continual learning | What it lacks | FPGATrain difference |
|---|---|---|---|---|---|---|---|
| **EILE** (Efficient Incremental Learning Engine, FPGA incremental learning literature) | Incremental / partial-layer update | Custom RTL / HLS | Task-specific simulation & FPGA eval | Fixed-point | Yes (incremental adaptation) | Reusable open-source Python-first toolchain & bit-exact full-MLP `cocotb` suite | Full parameterized RTL + Python bit-exact contract + FuseSoC reuse |
| **FPGA CNN Training Projects** (e.g., FPDeep / Darknet-based FPGA trainers) | Full or batch CNN backprop | HLS / vendor-tuned RTL | Functional accuracy & board timing | Float16 / Block-FP / Fixed-point | No | Small-device Verilog-2001 portability, stochastic rounding, and Python CLI packaging | Vendor-agnostic Verilog-2001 (`ft_` cores) + Python API/CLI |
| **FPGA GRU / BPTT Training Projects** (recurrent on-chip training accelerators) | BPTT / recurrent weight updates | Custom HLS or Verilog | Sequence simulation & FPGA eval | Fixed-point / mixed | Limited / online | Reusable MLP library packaging, adaptive precision control, continual replay gating | Integrated `ft_precision_ctl`, `ft_replay_buf`, `ft_task_gate` |
| **hls4ml** ([fastmachinelearning/hls4ml](https://github.com/fastmachinelearning/hls4ml)) | Inference-focused (no general on-chip backprop flow) | C++ HLS -> Vivado/Vitis/Catapult | C-sim / co-sim | `ap_fixed` | No | Complete on-chip backward pass, optimizer updates, and hardware LFSR stochastic rounding | Native Verilog-2001 forward + backward + SGD + stochastic rounding |
| **FINN** ([Xilinx/finn](https://github.com/Xilinx/finn)) | Inference-only (QAT in Brevitas on host) | Vivado HLS / RTL dataflow | PyVerilator / `cppsim` | Quantized / BNN (1–4 bit) | No | On-chip backpropagation and weight update hardware | Complete on-chip training loop directly in RTL |
| **OpenEye** (open embedded vision / FPGA ML pipelines) | Primarily inference / host-trained | Vendor/platform-coupled pipelines | Application-level tests | Mixed / INT8 | No | Reusable training RTL cores and bit-exact Python-to-Verilog verification | Standalone reusable training cores with `cocotb` golden vectors |
| **DNN+NeuroSim** ([neurosim/DNN_NeuroSim_V1.4](https://github.com/neurosim/DNN_NeuroSim_V1.4)) | Analytical / behavioral training modeling | C++ circuit/architecture estimator (not synthesizable RTL) | Analytical validation | Configurable quantized | No (standard training) | Synthesizable Verilog-2001 RTL and cycle-accurate hardware deployment | Real synthesizable RTL + Verilator/cocotb + FuseSoC + FPGA targets |
| **TinyCL** (Tiny Continual Learning / edge CL frameworks) | On-device / microcontroller or specialized CL | Mostly MCU C/C++ or task-specific hardware | Accuracy & memory profiling | INT8 / Float32 | Yes (CL focus) | Reusable open Verilog training library with hardware stochastic rounding | Hardware-native Verilog continual adaptation (`ft_replay_buf`, `ft_task_gate`) |
| **Incremental-Training FPGA Work** (last-layer / online adaptation engines) | Last-layer or partial fine-tuning | Application-specific RTL / HLS | Dataset-specific evaluation | Fixed-point | Yes (online adaptation) | Full multi-layer backprop, Python config-driven RTL export, bit-exact CI | Full N-layer MLP training + `PrecisionSearch` + CLI workflow |
| **Stochastic-Rounding Hardware Literature** (e.g., Gupta et al., ICML 2015; hardware SR units) | Numerical technique (often evaluated in software or isolated MACs) | Isolated arithmetic units or simulation studies | Statistical / numerical convergence | Low-bit fixed / FP | No | End-to-end packaged FPGA trainer integrating multiword LFSR SR across forward/backward/SGD | Multiword `u < r` `ft_stoch_round` verified lockstep against Python in full training |

## References
- Gupta, S., Agrawal, A., Gopalakrishnan, K., & Narayanan, P. (2015). *Deep Learning with Limited Numerical Precision.* ICML.
- Duarte, J. et al. (2018). *Fast inference of deep neural networks in FPGAs for particle physics (hls4ml).* JINST / `fastmachinelearning/hls4ml`.
- Umuroglu, Y. et al. (2017). *FINN: A Framework for Fast, Scalable Binarized Neural Network Inference.* FPGA / `Xilinx/finn`.
- Peng, X. et al. (2019). *DNN+NeuroSim: An End-to-End Benchmarking Framework for Compute-in-Memory Accelerators.* ICCAD.
