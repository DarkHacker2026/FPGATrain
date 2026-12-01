# FPGATrain Roadmap

- **Phase 0 (Done):** Repository structure, packaging, dual-licensing, CI skeleton, fixed-point & LFSR specifications, related work, and decision log.
- **Phase 1 & 1c (Done):** Bit-exact Python fixed-point reference (`src/fpgatrain/{quant,reference,model}`), MNIST representative sweeps (`10,000` train / `10,000` test, `94.61%` test accuracy), and `docs/results.md` accuracy baselines.
- **Phase 2 (Done):** Sequential, `cocotb` + Verilator gated build of all 16 `rtl/ft_*.v` cores (`0` mismatches per module) and end-to-end `ft_mlp_trainer`.
- **Phase 3 (Current — `0.1.0rc1`):** Public Python API, `fpgatrain` CLI, board-agnostic FuseSoC core (`fpgatrain.core`), 72-config Verilator/Python benchmark harness, simulator-first `SimulatedRuntime`, and free Yosys synthesis flow.
- **Phase 4 (Not Done / Pending):** Arty A7 / board UART/AXI host wrapper, `examples/arty_a7_uart/`, and `backend="fpga"` hardware runtime.
- **Phase 5 (Not Done / Pending):** Hardware-in-the-loop continual learning & adaptive precision sweeps.
- **Phase 6 (Not Done / Pending):** Place-and-route Fmax, post-implementation LUT/FF/BRAM/DSP, and board power/energy measurements.
