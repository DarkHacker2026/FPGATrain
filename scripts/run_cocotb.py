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


def run_ft_relu(sim: str) -> None:
    configs = [
        {"DATA_WIDTH": 8, "FRAC_BITS": 4},
        {"DATA_WIDTH": 16, "FRAC_BITS": 10},
        {"DATA_WIDTH": 20, "FRAC_BITS": 12},
    ]
    for idx, params in enumerate(configs):
        print(f"=== ft_relu [{idx+1}/{len(configs)}] params={params} ===", flush=True)
        _run_suite(
            sim=sim,
            toplevel="ft_relu",
            sources=[ROOT / "rtl" / "ft_relu.v"],
            test_module="test_ft_relu",
            build_dir=ROOT / "sim_build" / f"ft_relu_{idx}",
            params=params,
            vec_count=10000,
        )


def run_ft_relu_grad(sim: str) -> None:
    configs = [
        {"DATA_WIDTH": 8, "FRAC_BITS": 4},
        {"DATA_WIDTH": 16, "FRAC_BITS": 10},
        {"DATA_WIDTH": 20, "FRAC_BITS": 12},
    ]
    for idx, params in enumerate(configs):
        print(f"=== ft_relu_grad [{idx+1}/{len(configs)}] params={params} ===", flush=True)
        _run_suite(
            sim=sim,
            toplevel="ft_relu_grad",
            sources=[ROOT / "rtl" / "ft_relu_grad.v"],
            test_module="test_ft_relu_grad",
            build_dir=ROOT / "sim_build" / f"ft_relu_grad_{idx}",
            params=params,
            vec_count=10000,
        )


def run_ft_dense_fwd(sim: str) -> None:
    configs = [
        {
            "IN_DIM": 1,
            "OUT_DIM": 1,
            "P": 1,
            "ACT_WIDTH": 16,
            "ACT_FRAC": 10,
            "WEIGHT_WIDTH": 16,
            "WEIGHT_FRAC": 10,
            "ACC_WIDTH": 38,
            "ACC_FRAC": 20,
            "USE_BIAS": 0,
            "ROUND_MODE": 0,
            "SATURATE": 1,
            "LFSR_WIDTH": 16,
        },
        {
            "IN_DIM": 5,
            "OUT_DIM": 3,
            "P": 2,
            "ACT_WIDTH": 16,
            "ACT_FRAC": 10,
            "WEIGHT_WIDTH": 16,
            "WEIGHT_FRAC": 10,
            "ACC_WIDTH": 38,
            "ACC_FRAC": 20,
            "USE_BIAS": 1,
            "ROUND_MODE": 1,
            "SATURATE": 1,
            "LFSR_WIDTH": 16,
        },
        {
            "IN_DIM": 7,
            "OUT_DIM": 5,
            "P": 4,
            "ACT_WIDTH": 16,
            "ACT_FRAC": 10,
            "WEIGHT_WIDTH": 16,
            "WEIGHT_FRAC": 10,
            "ACC_WIDTH": 38,
            "ACC_FRAC": 20,
            "USE_BIAS": 1,
            "ROUND_MODE": 0,
            "SATURATE": 1,
            "LFSR_WIDTH": 16,
        },
        {
            "IN_DIM": 5,
            "OUT_DIM": 3,
            "P": 1,
            "ACT_WIDTH": 8,
            "ACT_FRAC": 4,
            "WEIGHT_WIDTH": 8,
            "WEIGHT_FRAC": 4,
            "ACC_WIDTH": 16,
            "ACC_FRAC": 8,
            "USE_BIAS": 1,
            "ROUND_MODE": 2,
            "SATURATE": 0,
            "LFSR_WIDTH": 16,
        },
        {
            "IN_DIM": 4,
            "OUT_DIM": 4,
            "P": 4,
            "ACT_WIDTH": 8,
            "ACT_FRAC": 4,
            "WEIGHT_WIDTH": 8,
            "WEIGHT_FRAC": 4,
            "ACC_WIDTH": 16,
            "ACC_FRAC": 8,
            "USE_BIAS": 1,
            "ROUND_MODE": 1,
            "SATURATE": 1,
            "LFSR_WIDTH": 16,
        },
    ]
    for idx, params in enumerate(configs):
        print(f"=== ft_dense_fwd [{idx+1}/{len(configs)}] params={params} ===", flush=True)
        _run_suite(
            sim=sim,
            toplevel="ft_dense_fwd",
            sources=[ROOT / "rtl" / "ft_stoch_round.v", ROOT / "rtl" / "ft_dense_fwd.v"],
            test_module="test_ft_dense_fwd",
            build_dir=ROOT / "sim_build" / f"ft_dense_fwd_{idx}",
            params=params,
            vec_count=10000,
        )


def run_ft_loss_grad(sim: str) -> None:
    configs = [
        {
            "NUM_CLASSES": 10,
            "PRED_WIDTH": 16,
            "PRED_FRAC": 10,
            "TARGET_WIDTH": 16,
            "TARGET_FRAC": 10,
            "GRAD_WIDTH": 16,
            "GRAD_FRAC": 12,
            "LOSS_WIDTH": 38,
            "LOSS_FRAC": 20,
            "SCALE_2X": 1,
            "ROUND_MODE": 1,
            "SATURATE": 1,
            "LFSR_WIDTH": 16,
        },
        {
            "NUM_CLASSES": 10,
            "PRED_WIDTH": 16,
            "PRED_FRAC": 10,
            "TARGET_WIDTH": 16,
            "TARGET_FRAC": 10,
            "GRAD_WIDTH": 16,
            "GRAD_FRAC": 12,
            "LOSS_WIDTH": 38,
            "LOSS_FRAC": 20,
            "SCALE_2X": 0,
            "ROUND_MODE": 0,
            "SATURATE": 1,
            "LFSR_WIDTH": 16,
        },
        {
            "NUM_CLASSES": 4,
            "PRED_WIDTH": 12,
            "PRED_FRAC": 8,
            "TARGET_WIDTH": 12,
            "TARGET_FRAC": 8,
            "GRAD_WIDTH": 10,
            "GRAD_FRAC": 4,
            "LOSS_WIDTH": 16,
            "LOSS_FRAC": 8,
            "SCALE_2X": 1,
            "ROUND_MODE": 1,
            "SATURATE": 1,
            "LFSR_WIDTH": 16,
        },
        {
            "NUM_CLASSES": 4,
            "PRED_WIDTH": 12,
            "PRED_FRAC": 8,
            "TARGET_WIDTH": 12,
            "TARGET_FRAC": 8,
            "GRAD_WIDTH": 10,
            "GRAD_FRAC": 4,
            "LOSS_WIDTH": 16,
            "LOSS_FRAC": 8,
            "SCALE_2X": 0,
            "ROUND_MODE": 2,
            "SATURATE": 0,
            "LFSR_WIDTH": 16,
        },
        {
            "NUM_CLASSES": 1,
            "PRED_WIDTH": 8,
            "PRED_FRAC": 4,
            "TARGET_WIDTH": 8,
            "TARGET_FRAC": 4,
            "GRAD_WIDTH": 8,
            "GRAD_FRAC": 4,
            "LOSS_WIDTH": 16,
            "LOSS_FRAC": 8,
            "SCALE_2X": 1,
            "ROUND_MODE": 0,
            "SATURATE": 1,
            "LFSR_WIDTH": 16,
        },
    ]
    for idx, params in enumerate(configs):
        print(f"=== ft_loss_grad [{idx+1}/{len(configs)}] params={params} ===", flush=True)
        _run_suite(
            sim=sim,
            toplevel="ft_loss_grad",
            sources=[ROOT / "rtl" / "ft_stoch_round.v", ROOT / "rtl" / "ft_loss_grad.v"],
            test_module="test_ft_loss_grad",
            build_dir=ROOT / "sim_build" / f"ft_loss_grad_{idx}",
            params=params,
            vec_count=10000,
        )


def run_ft_dense_bwd(sim: str) -> None:
    configs = [
        {
            "IN_DIM": 1,
            "OUT_DIM": 1,
            "P": 1,
            "ACT_WIDTH": 16,
            "ACT_FRAC": 10,
            "WEIGHT_WIDTH": 16,
            "WEIGHT_FRAC": 10,
            "GRAD_OUT_WIDTH": 16,
            "GRAD_OUT_FRAC": 12,
            "GRAD_IN_WIDTH": 16,
            "GRAD_IN_FRAC": 12,
            "WEIGHT_GRAD_WIDTH": 16,
            "WEIGHT_GRAD_FRAC": 12,
            "ACC_WIDTH": 38,
            "ACC_FRAC": 22,
            "ROUND_MODE": 0,
            "SATURATE": 1,
            "LFSR_WIDTH": 16,
        },
        {
            "IN_DIM": 4,
            "OUT_DIM": 3,
            "P": 2,
            "ACT_WIDTH": 16,
            "ACT_FRAC": 10,
            "WEIGHT_WIDTH": 16,
            "WEIGHT_FRAC": 10,
            "GRAD_OUT_WIDTH": 16,
            "GRAD_OUT_FRAC": 12,
            "GRAD_IN_WIDTH": 16,
            "GRAD_IN_FRAC": 12,
            "WEIGHT_GRAD_WIDTH": 16,
            "WEIGHT_GRAD_FRAC": 12,
            "ACC_WIDTH": 38,
            "ACC_FRAC": 22,
            "ROUND_MODE": 1,
            "SATURATE": 1,
            "LFSR_WIDTH": 16,
        },
        {
            "IN_DIM": 5,
            "OUT_DIM": 3,
            "P": 2,
            "ACT_WIDTH": 16,
            "ACT_FRAC": 10,
            "WEIGHT_WIDTH": 16,
            "WEIGHT_FRAC": 10,
            "GRAD_OUT_WIDTH": 16,
            "GRAD_OUT_FRAC": 12,
            "GRAD_IN_WIDTH": 16,
            "GRAD_IN_FRAC": 12,
            "WEIGHT_GRAD_WIDTH": 16,
            "WEIGHT_GRAD_FRAC": 12,
            "ACC_WIDTH": 38,
            "ACC_FRAC": 22,
            "ROUND_MODE": 1,
            "SATURATE": 1,
            "LFSR_WIDTH": 16,
        },
        {
            "IN_DIM": 7,
            "OUT_DIM": 5,
            "P": 4,
            "ACT_WIDTH": 16,
            "ACT_FRAC": 10,
            "WEIGHT_WIDTH": 16,
            "WEIGHT_FRAC": 10,
            "GRAD_OUT_WIDTH": 16,
            "GRAD_OUT_FRAC": 12,
            "GRAD_IN_WIDTH": 16,
            "GRAD_IN_FRAC": 12,
            "WEIGHT_GRAD_WIDTH": 16,
            "WEIGHT_GRAD_FRAC": 12,
            "ACC_WIDTH": 38,
            "ACC_FRAC": 22,
            "ROUND_MODE": 0,
            "SATURATE": 1,
            "LFSR_WIDTH": 16,
        },
        {
            "IN_DIM": 5,
            "OUT_DIM": 3,
            "P": 1,
            "ACT_WIDTH": 8,
            "ACT_FRAC": 4,
            "WEIGHT_WIDTH": 8,
            "WEIGHT_FRAC": 4,
            "GRAD_OUT_WIDTH": 8,
            "GRAD_OUT_FRAC": 4,
            "GRAD_IN_WIDTH": 8,
            "GRAD_IN_FRAC": 4,
            "WEIGHT_GRAD_WIDTH": 8,
            "WEIGHT_GRAD_FRAC": 4,
            "ACC_WIDTH": 16,
            "ACC_FRAC": 8,
            "ROUND_MODE": 2,
            "SATURATE": 0,
            "LFSR_WIDTH": 16,
        },
    ]
    for idx, params in enumerate(configs):
        print(f"=== ft_dense_bwd [{idx+1}/{len(configs)}] params={params} ===", flush=True)
        _run_suite(
            sim=sim,
            toplevel="ft_dense_bwd",
            sources=[ROOT / "rtl" / "ft_stoch_round.v", ROOT / "rtl" / "ft_dense_bwd.v"],
            test_module="test_ft_dense_bwd",
            build_dir=ROOT / "sim_build" / f"ft_dense_bwd_{idx}",
            params=params,
            vec_count=10000,
        )


def run_ft_pow2_scale(sim: str) -> None:
    configs = [
        {
            "IN_WIDTH": 16,
            "IN_FRAC": 12,
            "OUT_WIDTH": 16,
            "OUT_FRAC": 10,
            "SCALE_SHIFT": -7,
            "ROUND_MODE": 1,
            "SATURATE": 1,
            "LFSR_WIDTH": 16,
        },
        {
            "IN_WIDTH": 22,
            "IN_FRAC": 14,
            "OUT_WIDTH": 23,
            "OUT_FRAC": 14,
            "SCALE_SHIFT": -1,
            "ROUND_MODE": 1,
            "SATURATE": 1,
            "LFSR_WIDTH": 16,
        },
        {
            "IN_WIDTH": 16,
            "IN_FRAC": 10,
            "OUT_WIDTH": 16,
            "OUT_FRAC": 12,
            "SCALE_SHIFT": 0,
            "ROUND_MODE": 0,
            "SATURATE": 1,
            "LFSR_WIDTH": 16,
        },
        {
            "IN_WIDTH": 16,
            "IN_FRAC": 12,
            "OUT_WIDTH": 12,
            "OUT_FRAC": 8,
            "SCALE_SHIFT": -4,
            "ROUND_MODE": 2,
            "SATURATE": 0,
            "LFSR_WIDTH": 16,
        },
    ]
    for idx, params in enumerate(configs):
        print(f"=== ft_pow2_scale [{idx+1}/{len(configs)}] params={params} ===", flush=True)
        _run_suite(
            sim=sim,
            toplevel="ft_pow2_scale",
            sources=[ROOT / "rtl" / "ft_stoch_round.v", ROOT / "rtl" / "ft_pow2_scale.v"],
            test_module="test_ft_pow2_scale",
            build_dir=ROOT / "sim_build" / f"ft_pow2_scale_{idx}",
            params=params,
            vec_count=10000,
        )


def run_ft_sgd_update(sim: str) -> None:
    configs = [
        {
            "WEIGHT_WIDTH": 16,
            "WEIGHT_FRAC": 10,
            "GRAD_WIDTH": 16,
            "GRAD_FRAC": 12,
            "OPT_STATE_WIDTH": 22,
            "OPT_STATE_FRAC": 14,
            "LR_SHIFT": -7,
            "USE_MOMENTUM": 0,
            "ROUND_MODE": 1,
            "SATURATE": 1,
            "LFSR_WIDTH": 16,
        },
        {
            "WEIGHT_WIDTH": 16,
            "WEIGHT_FRAC": 10,
            "GRAD_WIDTH": 16,
            "GRAD_FRAC": 12,
            "OPT_STATE_WIDTH": 22,
            "OPT_STATE_FRAC": 14,
            "LR_SHIFT": -10,
            "USE_MOMENTUM": 0,
            "ROUND_MODE": 0,
            "SATURATE": 1,
            "LFSR_WIDTH": 16,
        },
        {
            "WEIGHT_WIDTH": 16,
            "WEIGHT_FRAC": 10,
            "GRAD_WIDTH": 16,
            "GRAD_FRAC": 12,
            "OPT_STATE_WIDTH": 22,
            "OPT_STATE_FRAC": 14,
            "LR_SHIFT": -4,
            "USE_MOMENTUM": 0,
            "ROUND_MODE": 2,
            "SATURATE": 0,
            "LFSR_WIDTH": 16,
        },
        {
            "WEIGHT_WIDTH": 16,
            "WEIGHT_FRAC": 10,
            "GRAD_WIDTH": 16,
            "GRAD_FRAC": 12,
            "OPT_STATE_WIDTH": 22,
            "OPT_STATE_FRAC": 14,
            "LR_SHIFT": -7,
            "USE_MOMENTUM": 1,
            "ROUND_MODE": 1,
            "SATURATE": 1,
            "LFSR_WIDTH": 16,
        },
        {
            "WEIGHT_WIDTH": 12,
            "WEIGHT_FRAC": 8,
            "GRAD_WIDTH": 12,
            "GRAD_FRAC": 8,
            "OPT_STATE_WIDTH": 16,
            "OPT_STATE_FRAC": 10,
            "LR_SHIFT": -7,
            "USE_MOMENTUM": 1,
            "ROUND_MODE": 0,
            "SATURATE": 0,
            "LFSR_WIDTH": 16,
        },
    ]
    for idx, params in enumerate(configs):
        print(f"=== ft_sgd_update [{idx+1}/{len(configs)}] params={params} ===", flush=True)
        _run_suite(
            sim=sim,
            toplevel="ft_sgd_update",
            sources=[
                ROOT / "rtl" / "ft_stoch_round.v",
                ROOT / "rtl" / "ft_pow2_scale.v",
                ROOT / "rtl" / "ft_sgd_update.v",
            ],
            test_module="test_ft_sgd_update",
            build_dir=ROOT / "sim_build" / f"ft_sgd_update_{idx}",
            params=params,
            vec_count=10000,
        )


def run_ft_momentum(sim: str) -> None:
    configs = [
        {
            "OPT_STATE_WIDTH": 22,
            "OPT_STATE_FRAC": 14,
            "GRAD_WIDTH": 16,
            "GRAD_FRAC": 12,
            "LR_SHIFT": -7,
            "MOMENTUM_SHIFT": 1,
            "ROUND_MODE": 1,
            "SATURATE": 1,
            "LFSR_WIDTH": 16,
        },
        {
            "OPT_STATE_WIDTH": 22,
            "OPT_STATE_FRAC": 14,
            "GRAD_WIDTH": 16,
            "GRAD_FRAC": 12,
            "LR_SHIFT": -10,
            "MOMENTUM_SHIFT": 2,
            "ROUND_MODE": 0,
            "SATURATE": 1,
            "LFSR_WIDTH": 16,
        },
        {
            "OPT_STATE_WIDTH": 22,
            "OPT_STATE_FRAC": 14,
            "GRAD_WIDTH": 16,
            "GRAD_FRAC": 12,
            "LR_SHIFT": -4,
            "MOMENTUM_SHIFT": 3,
            "ROUND_MODE": 1,
            "SATURATE": 1,
            "LFSR_WIDTH": 16,
        },
        {
            "OPT_STATE_WIDTH": 16,
            "OPT_STATE_FRAC": 10,
            "GRAD_WIDTH": 16,
            "GRAD_FRAC": 10,
            "LR_SHIFT": -7,
            "MOMENTUM_SHIFT": 4,
            "ROUND_MODE": 2,
            "SATURATE": 0,
            "LFSR_WIDTH": 16,
        },
    ]
    for idx, params in enumerate(configs):
        print(f"=== ft_momentum [{idx+1}/{len(configs)}] params={params} ===", flush=True)
        _run_suite(
            sim=sim,
            toplevel="ft_momentum",
            sources=[
                ROOT / "rtl" / "ft_stoch_round.v",
                ROOT / "rtl" / "ft_pow2_scale.v",
                ROOT / "rtl" / "ft_momentum.v",
            ],
            test_module="test_ft_momentum",
            build_dir=ROOT / "sim_build" / f"ft_momentum_{idx}",
            params=params,
            vec_count=10000,
        )


def run_ft_precision_ctl(sim: str) -> None:
    configs = [
        {"NUM_LAYERS": 2, "ADAPT_ENABLE": 1, "HYSTERESIS_COOLDOWN": 2},
        {"NUM_LAYERS": 2, "ADAPT_ENABLE": 0, "HYSTERESIS_COOLDOWN": 2},
        {"NUM_LAYERS": 4, "ADAPT_ENABLE": 1, "HYSTERESIS_COOLDOWN": 0, "LOSS_PATIENCE": 2},
    ]
    for idx, params in enumerate(configs):
        print(f"=== ft_precision_ctl [{idx+1}/{len(configs)}] params={params} ===", flush=True)
        _run_suite(
            sim=sim,
            toplevel="ft_precision_ctl",
            sources=[ROOT / "rtl" / "ft_precision_ctl.v"],
            test_module="test_ft_precision_ctl",
            build_dir=ROOT / "sim_build" / f"ft_precision_ctl_{idx}",
            params=params,
            vec_count=10000,
        )


def run_ft_replay_buf(sim: str) -> None:
    configs = [
        {"DEPTH": 16, "SAMPLE_WIDTH": 16, "ADDR_WIDTH": 5, "SEED": 0xA5A5, "LFSR_WIDTH": 16},
        {"DEPTH": 8, "SAMPLE_WIDTH": 12, "ADDR_WIDTH": 4, "SEED": 0x5A, "LFSR_WIDTH": 8},
        {"DEPTH": 12, "SAMPLE_WIDTH": 20, "ADDR_WIDTH": 4, "SEED": 0x123456, "LFSR_WIDTH": 24},
    ]
    for idx, params in enumerate(configs):
        print(f"=== ft_replay_buf [{idx+1}/{len(configs)}] params={params} ===", flush=True)
        _run_suite(
            sim=sim,
            toplevel="ft_replay_buf",
            sources=[ROOT / "rtl" / "ft_lfsr.v", ROOT / "rtl" / "ft_replay_buf.v"],
            test_module="test_ft_replay_buf",
            build_dir=ROOT / "sim_build" / f"ft_replay_buf_{idx}",
            params=params,
            vec_count=10000,
        )


def run_ft_task_gate(sim: str) -> None:
    configs = [
        {"NUM_LAYERS": 2, "NUM_TASKS": 4, "LR_SHIFT_WIDTH": 4},
        {"NUM_LAYERS": 4, "NUM_TASKS": 4, "LR_SHIFT_WIDTH": 4},
        {"NUM_LAYERS": 3, "NUM_TASKS": 4, "LR_SHIFT_WIDTH": 5},
    ]
    for idx, params in enumerate(configs):
        print(f"=== ft_task_gate [{idx+1}/{len(configs)}] params={params} ===", flush=True)
        _run_suite(
            sim=sim,
            toplevel="ft_task_gate",
            sources=[ROOT / "rtl" / "ft_task_gate.v"],
            test_module="test_ft_task_gate",
            build_dir=ROOT / "sim_build" / f"ft_task_gate_{idx}",
            params=params,
            vec_count=10000,
        )


def run_ft_train_ctrl(sim: str) -> None:
    configs = [
        {"NUM_LAYERS": 1, "IN_DIM": 4, "HIDDEN_DIM": 4, "OUT_DIM": 3, "BATCH_SIZE": 1},
        {"NUM_LAYERS": 2, "IN_DIM": 4, "HIDDEN_DIM": 4, "OUT_DIM": 3, "BATCH_SIZE": 1},
        {"NUM_LAYERS": 2, "IN_DIM": 5, "HIDDEN_DIM": 4, "OUT_DIM": 3, "BATCH_SIZE": 2},
        {"NUM_LAYERS": 2, "IN_DIM": 4, "HIDDEN_DIM": 3, "OUT_DIM": 2, "BATCH_SIZE": 4},
    ]
    for idx, params in enumerate(configs):
        print(f"=== ft_train_ctrl [{idx+1}/{len(configs)}] params={params} ===", flush=True)
        _run_suite(
            sim=sim,
            toplevel="ft_train_ctrl",
            sources=[ROOT / "rtl" / "ft_train_ctrl.v"],
            test_module="test_ft_train_ctrl",
            build_dir=ROOT / "sim_build" / f"ft_train_ctrl_{idx}",
            params=params,
            vec_count=10000,
        )


def run_ft_mlp_trainer(sim: str) -> None:
    configs = [
        {"NUM_LAYERS": 1, "IN_DIM": 4, "HIDDEN_DIM": 4, "OUT_DIM": 3, "BATCH_SIZE": 1},
        {"NUM_LAYERS": 2, "IN_DIM": 4, "HIDDEN_DIM": 4, "OUT_DIM": 3, "BATCH_SIZE": 1},
        {"NUM_LAYERS": 2, "IN_DIM": 5, "HIDDEN_DIM": 4, "OUT_DIM": 3, "BATCH_SIZE": 2},
        {"NUM_LAYERS": 2, "IN_DIM": 4, "HIDDEN_DIM": 3, "OUT_DIM": 2, "BATCH_SIZE": 4},
        {
            "NUM_LAYERS": 2,
            "IN_DIM": 4,
            "HIDDEN_DIM": 4,
            "OUT_DIM": 3,
            "P": 2,
            "BATCH_SIZE": 1,
            "USE_BIAS": 0,
            "ADAPT_ENABLE": 1,
        },
    ]
    sources = [
        ROOT / "rtl" / "ft_lfsr.v",
        ROOT / "rtl" / "ft_stoch_round.v",
        ROOT / "rtl" / "ft_fx_mac.v",
        ROOT / "rtl" / "ft_dense_fwd.v",
        ROOT / "rtl" / "ft_relu.v",
        ROOT / "rtl" / "ft_loss_grad.v",
        ROOT / "rtl" / "ft_dense_bwd.v",
        ROOT / "rtl" / "ft_relu_grad.v",
        ROOT / "rtl" / "ft_pow2_scale.v",
        ROOT / "rtl" / "ft_momentum.v",
        ROOT / "rtl" / "ft_sgd_update.v",
        ROOT / "rtl" / "ft_precision_ctl.v",
        ROOT / "rtl" / "ft_replay_buf.v",
        ROOT / "rtl" / "ft_task_gate.v",
        ROOT / "rtl" / "ft_train_ctrl.v",
        ROOT / "rtl" / "ft_mlp_trainer.v",
    ]
    for idx, params in enumerate(configs):
        print(f"=== ft_mlp_trainer [{idx+1}/{len(configs)}] params={params} ===", flush=True)
        _run_suite(
            sim=sim,
            toplevel="ft_mlp_trainer",
            sources=sources,
            test_module="test_ft_mlp_trainer",
            build_dir=ROOT / "sim_build" / f"ft_mlp_trainer_{idx}",
            params=params,
            vec_count=10000,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run FPGATrain cocotb verification suites.")
    parser.add_argument("--sim", default=os.environ.get("SIM", "verilator"))
    parser.add_argument(
        "--module",
        choices=[
            "ft_lfsr",
            "ft_stoch_round",
            "ft_fx_mac",
            "ft_relu",
            "ft_relu_grad",
            "ft_dense_fwd",
            "ft_loss_grad",
            "ft_dense_bwd",
            "ft_pow2_scale",
            "ft_sgd_update",
            "ft_momentum",
            "ft_precision_ctl",
            "ft_replay_buf",
            "ft_task_gate",
            "ft_train_ctrl",
            "ft_mlp_trainer",
        ],
    )
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args(argv)

    if args.all or args.module is None:
        run_ft_lfsr(args.sim)
        run_ft_stoch_round(args.sim)
        run_ft_fx_mac(args.sim)
        run_ft_relu(args.sim)
        run_ft_relu_grad(args.sim)
        run_ft_dense_fwd(args.sim)
        run_ft_loss_grad(args.sim)
        run_ft_dense_bwd(args.sim)
        run_ft_pow2_scale(args.sim)
        run_ft_sgd_update(args.sim)
        run_ft_momentum(args.sim)
        run_ft_precision_ctl(args.sim)
        run_ft_replay_buf(args.sim)
        run_ft_task_gate(args.sim)
        run_ft_train_ctrl(args.sim)
        run_ft_mlp_trainer(args.sim)
    elif args.module == "ft_lfsr":
        run_ft_lfsr(args.sim)
    elif args.module == "ft_stoch_round":
        run_ft_stoch_round(args.sim)
    elif args.module == "ft_fx_mac":
        run_ft_fx_mac(args.sim)
    elif args.module == "ft_relu":
        run_ft_relu(args.sim)
    elif args.module == "ft_relu_grad":
        run_ft_relu_grad(args.sim)
    elif args.module == "ft_dense_fwd":
        run_ft_dense_fwd(args.sim)
    elif args.module == "ft_loss_grad":
        run_ft_loss_grad(args.sim)
    elif args.module == "ft_dense_bwd":
        run_ft_dense_bwd(args.sim)
    elif args.module == "ft_pow2_scale":
        run_ft_pow2_scale(args.sim)
    elif args.module == "ft_sgd_update":
        run_ft_sgd_update(args.sim)
    elif args.module == "ft_momentum":
        run_ft_momentum(args.sim)
    elif args.module == "ft_precision_ctl":
        run_ft_precision_ctl(args.sim)
    elif args.module == "ft_replay_buf":
        run_ft_replay_buf(args.sim)
    elif args.module == "ft_task_gate":
        run_ft_task_gate(args.sim)
    elif args.module == "ft_train_ctrl":
        run_ft_train_ctrl(args.sim)
    elif args.module == "ft_mlp_trainer":
        run_ft_mlp_trainer(args.sim)

    print("ALL REQUESTED COCOTB SUITES PASSED (0 MISMATCHES)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
