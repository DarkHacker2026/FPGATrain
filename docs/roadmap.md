# FPGATrain Roadmap

- **Phase 0 (Current):** Repository structure, packaging, dual-licensing, CI skeleton, fixed-point & LFSR specifications, related work, and decision log.
- **Phase 1:** Bit-exact Python fixed-point reference (`src/fpgatrain/{quant,reference,model}`), MNIST representative sweeps ($\ge 10{,}000$ train / $10{,}000$ test), and `docs/results.md` accuracy baselines.
- **Phase 2:** Sequential, `cocotb` + Verilator gated build of all `rtl/ft_*.v` cores (0 mismatches required per module).
- **Phase 3:** End-to-end `ft_mlp_trainer` simulation (1,000 bit-exact steps on downsized MNIST + `784-64-10` smoke test).
- **Phase 4:** Arty A7 UART host wrapper, `examples/arty_a7_uart/`, FuseSoC integration, and `fpgatrain.runtime` host client.
- **Phase 5:** Continual learning (`ft_replay_buf`, `ft_task_gate`), adaptive precision (`ft_precision_ctl`), `PrecisionSearch`, and scaling sweeps.
- **Phase 6:** Reproducible CPU/GPU/RTL/FPGA benchmarks with strict provenance labels.
- **Phase 7:** Complete documentation, wheel/sdist verification in clean venv, `v0.1.0` tag, and GitHub release.
