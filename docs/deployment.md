# Hardware Deployment (Placeholder — Phase 4+)

> **Status:** `PENDING` (Target board: Digilent Arty A7-35T / A7-100T via UART).

All board-specific HDL wrappers (`top.v` inverting active-low board reset to active-high `rst`) and pin constraints (`constraints.xdc`) reside in `examples/arty_a7_uart/`, never inside `rtl/`.
