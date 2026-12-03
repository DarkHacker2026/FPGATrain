# Copyright (c) 2026 FPGATrain contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pathlib import Path

from cocotb_tools.runner import get_runner

ROOT = Path(__file__).resolve().parents[3]
SRCS = [
    str(ROOT / "rtl/board/ft_uart_rx.v"),
    str(ROOT / "rtl/board/ft_uart_tx.v"),
    str(ROOT / "rtl/board/ft_reset_sync.v"),
    str(ROOT / "rtl/board/ft_clk_gen.v"),
    str(ROOT / "rtl/board/ft_cmd_parser.v"),
    str(ROOT / "rtl/board/ft_board_top.v"),
]


def main() -> None:
    import os

    bauds_str = os.environ.get("FT_BOARD_BAUDS", "3000000,115200")
    bauds = [int(b.strip()) for b in bauds_str.split(",") if b.strip()]
    runner = get_runner("verilator")
    for baud in bauds:
        timeout_cycles = 5000 if baud == 3000000 else 150000
        runner.build(
            sources=SRCS,
            hdl_toplevel="ft_board_top",
            build_dir=str(ROOT / f"sim_build/board_{baud}"),
            parameters={"BAUD": baud, "TIMEOUT_CYCLES": timeout_cycles},
            build_args=[
                "-Wall",
                "-Wno-DECLFILENAME",
                f"-I{ROOT / 'rtl'}",
                f"-I{ROOT / 'rtl/board'}",
                "-y",
                str(ROOT / "rtl"),
            ],
            always=True,
        )
        runner.test(
            hdl_toplevel="ft_board_top",
            test_module="test_ft_board_top",
            test_dir=str(Path(__file__).resolve().parent),
            extra_env={"FT_BOARD_BAUD": str(baud)},
        )


if __name__ == "__main__":
    main()
