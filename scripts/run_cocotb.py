# SPDX-License-Identifier: Apache-2.0
"""Run cocotb verification suites across parameterized RTL configurations."""

from __future__ import annotations

import argparse
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from cocotb_tools.runner import get_runner

ROOT = Path(__file__).resolve().parent.parent


def _run_suite(
    *,
    sim: str,
    toplevel: str,
    sources: list[Path],
    test_module: str,
    build_dir: Path,
    params: dict[str, Any],
    vec_count: int,
) -> None:
    runner = get_runner(sim)
    build_args = ["-Wall", "-Wno-DECLFILENAME"] if sim == "verilator" else ["-g2001"]
    runner.build(
        sources=[str(s) for s in sources],
        includes=[str(ROOT / "rtl")],
        hdl_toplevel=toplevel,
        build_dir=str(build_dir),
        parameters=params,
        build_args=build_args,
        always=True,
    )
    extra_env = {
        "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'tb' / toplevel}",
        "FT_VEC_COUNT": str(vec_count),
    }
    results_xml = runner.test(
        hdl_toplevel=toplevel,
        test_module=test_module,
        build_dir=str(build_dir),
        test_dir=str(ROOT / "tb" / toplevel),
        extra_env=extra_env,
    )
    tree = ET.parse(results_xml)
    if tree.findall(".//failure") or tree.findall(".//error"):
        raise RuntimeError(f"cocotb test failure in {results_xml}")


def run_ft_lfsr(sim: str) -> None:
    configs = [
        {"LFSR_WIDTH": 16, "SEED": 0xA5A5},
        {"LFSR_WIDTH": 8, "SEED": 0x5A},
        {"LFSR_WIDTH": 12, "SEED": 0x5A3},
        {"LFSR_WIDTH": 24, "SEED": 0xABCDEF},
        {"LFSR_WIDTH": 32, "SEED": 0xCAFEBABE},
        {"LFSR_WIDTH": 16, "SEED": 0},  # zero-seed reset fallback to 1
    ]
    for idx, params in enumerate(configs):
        print(f"=== ft_lfsr [{idx+1}/{len(configs)}] params={params} ===", flush=True)
        _run_suite(
            sim=sim,
            toplevel="ft_lfsr",
            sources=[ROOT / "rtl" / "ft_lfsr.v"],
            test_module="test_ft_lfsr",
            build_dir=ROOT / "sim_build" / f"ft_lfsr_{idx}",
            params=params,
            vec_count=10000,
        )


def run_ft_stoch_round(sim: str) -> None:
    configs: list[tuple[dict[str, Any], int]] = [
        (
            {
                "IN_WIDTH": 20,
                "OUT_WIDTH": 16,
                "SHIFT": 4,
                "ROUND_MODE": 1,
                "SATURATE": 1,
                "LFSR_WIDTH": 16,
            },
            10000,
        ),
        (
            {
                "IN_WIDTH": 20,
                "OUT_WIDTH": 16,
                "SHIFT": 4,
                "ROUND_MODE": 0,
                "SATURATE": 1,
                "LFSR_WIDTH": 16,
            },
            1000,
        ),
        (
            {
                "IN_WIDTH": 20,
                "OUT_WIDTH": 16,
                "SHIFT": 4,
                "ROUND_MODE": 2,
                "SATURATE": 0,
                "LFSR_WIDTH": 16,
            },
            1000,
        ),
        (
            {
                "IN_WIDTH": 16,
                "OUT_WIDTH": 12,
                "SHIFT": 2,
                "ROUND_MODE": 1,
                "SATURATE": 1,
                "LFSR_WIDTH": 16,
            },
            1000,
        ),
        (
            {
                "IN_WIDTH": 24,
                "OUT_WIDTH": 8,
                "SHIFT": 19,
                "ROUND_MODE": 1,
                "SATURATE": 1,
                "LFSR_WIDTH": 8,
            },
            500,
        ),
        (
            {
                "IN_WIDTH": 16,
                "OUT_WIDTH": 8,
                "SHIFT": 0,
                "ROUND_MODE": 1,
                "SATURATE": 1,
                "LFSR_WIDTH": 16,
            },
            500,
        ),
    ]
    for idx, (params, nvec) in enumerate(configs):
        print(
            f"=== ft_stoch_round [{idx+1}/{len(configs)}] vec={nvec} params={params} ===",
            flush=True,
        )
        _run_suite(
            sim=sim,
            toplevel="ft_stoch_round",
            sources=[ROOT / "rtl" / "ft_stoch_round.v"],
            test_module="test_ft_stoch_round",
            build_dir=ROOT / "sim_build" / f"ft_stoch_round_{idx}",
            params=params,
            vec_count=nvec,
        )


def run_ft_fx_mac(sim: str) -> None:
    configs: list[tuple[dict[str, Any], int]] = [
        (
            {
                "A_WIDTH": 8,
                "A_FRAC": 4,
                "B_WIDTH": 8,
                "B_FRAC": 4,
                "ACC_WIDTH": 20,
                "ACC_FRAC": 8,
                "ROUND_MODE": 0,
                "SATURATE": 1,
                "LFSR_WIDTH": 16,
            },
            10000,
        ),
        (
            {
                "A_WIDTH": 8,
                "A_FRAC": 4,
                "B_WIDTH": 8,
                "B_FRAC": 4,
                "ACC_WIDTH": 8,
                "ACC_FRAC": 8,
                "ROUND_MODE": 0,
                "SATURATE": 1,
                "LFSR_WIDTH": 16,
            },
            1000,
        ),
        (
            {
                "A_WIDTH": 8,
                "A_FRAC": 4,
                "B_WIDTH": 8,
                "B_FRAC": 4,
                "ACC_WIDTH": 8,
                "ACC_FRAC": 8,
                "ROUND_MODE": 0,
                "SATURATE": 0,
                "LFSR_WIDTH": 16,
            },
            1000,
        ),
        (
            {
                "A_WIDTH": 8,
                "A_FRAC": 6,
                "B_WIDTH": 8,
                "B_FRAC": 6,
                "ACC_WIDTH": 16,
                "ACC_FRAC": 6,
                "ROUND_MODE": 1,
                "SATURATE": 1,
                "LFSR_WIDTH": 16,
            },
            1000,
        ),
        (
            {
                "A_WIDTH": 8,
                "A_FRAC": 2,
                "B_WIDTH": 8,
                "B_FRAC": 2,
                "ACC_WIDTH": 20,
                "ACC_FRAC": 8,
                "ROUND_MODE": 0,
                "SATURATE": 1,
                "LFSR_WIDTH": 16,
            },
            1000,
        ),
    ]
    for idx, (params, nvec) in enumerate(configs):
        print(
            f"=== ft_fx_mac [{idx+1}/{len(configs)}] vec={nvec} params={params} ===",
            flush=True,
        )
        _run_suite(
            sim=sim,
            toplevel="ft_fx_mac",
            sources=[ROOT / "rtl" / "ft_stoch_round.v", ROOT / "rtl" / "ft_fx_mac.v"],
            test_module="test_ft_fx_mac",
            build_dir=ROOT / "sim_build" / f"ft_fx_mac_{idx}",
            params=params,
            vec_count=nvec,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run FPGATrain cocotb verification suites.")
    parser.add_argument("--sim", default=os.environ.get("SIM", "verilator"))
    parser.add_argument("--module", choices=["ft_lfsr", "ft_stoch_round", "ft_fx_mac"])
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args(argv)

    if args.all or args.module is None:
        run_ft_lfsr(args.sim)
        run_ft_stoch_round(args.sim)
        run_ft_fx_mac(args.sim)
    elif args.module == "ft_lfsr":
        run_ft_lfsr(args.sim)
    elif args.module == "ft_stoch_round":
        run_ft_stoch_round(args.sim)
    elif args.module == "ft_fx_mac":
        run_ft_fx_mac(args.sim)

    print("ALL REQUESTED COCOTB SUITES PASSED (0 MISMATCHES)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
