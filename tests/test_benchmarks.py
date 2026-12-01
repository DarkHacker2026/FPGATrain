# SPDX-License-Identifier: Apache-2.0
"""Tests for Phase 3 Part 2 FuseSoC integration and benchmark harness."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from fpgatrain import (
    BenchmarkCase,
    MLPConfig,
    default_matrix_cases,
    format_benchmark_summary,
    generate_rtl,
    run_benchmark_case,
    run_benchmark_suite,
    strip_wall_clock_timing,
)

ROOT = Path(__file__).resolve().parent.parent


def test_default_matrix_coverage() -> None:
    """Verify default sweep enumerates NUM_LAYERS(1,2) x B(1,2,4) x P(1,2,4) x MOM x REP."""
    cases = default_matrix_cases()
    assert len(cases) == 2 * 3 * 3 * 2 * 2  # 72 configurations

    seen_layers = {c.num_layers for c in cases}
    seen_batches = {c.batch_size for c in cases}
    seen_p = {c.p_lanes for c in cases}
    seen_mom = {c.use_momentum for c in cases}
    seen_rep = {c.replay_en for c in cases}

    assert seen_layers == {1, 2}
    assert seen_batches == {1, 2, 4}
    assert seen_p == {1, 2, 4}
    assert seen_mom == {False, True}
    assert seen_rep == {False, True}


def test_benchmark_reference_metrics_and_determinism(tmp_path: Path) -> None:
    """Verify benchmark output structure and bit-exact determinism when timing is stripped."""
    cases = [
        BenchmarkCase(num_layers=1, batch_size=1, p_lanes=1, use_momentum=False, replay_en=False),
        BenchmarkCase(num_layers=2, batch_size=2, p_lanes=2, use_momentum=True, replay_en=True),
        BenchmarkCase(num_layers=2, batch_size=4, p_lanes=4, use_momentum=True, replay_en=False),
    ]
    p1 = run_benchmark_suite(cases, passes_ref=3, passes_sim=3, mode="reference")
    p2 = run_benchmark_suite(cases, passes_ref=3, passes_sim=3, mode="reference")

    assert p1["metadata"]["case_count"] == 3
    assert len(p1["cases"]) == 3
    for entry in p1["cases"]:
        assert entry["seed"] == 0xA5A5
        assert entry["total_params"] > 0
        assert entry["param_updates_per_pass"] > 0
        assert entry["timing"]["python_ref_runtime_s"] > 0.0
        assert entry["memory_footprint"]["rtl_total_onchip_bytes"] > 0
        assert entry["memory_footprint"]["python_ref_peak_tracemalloc_bytes"] >= 0

    d1 = strip_wall_clock_timing(p1)
    d2 = strip_wall_clock_timing(p2)
    assert json.dumps(d1, sort_keys=True) == json.dumps(d2, sort_keys=True)

    summary = format_benchmark_summary(p1)
    assert "# FPGATrain Benchmark Summary" in summary
    assert "L2_B4_P4_mom1_rep0" in summary


def test_generated_rtl_reproducibility(tmp_path: Path) -> None:
    """Verify generate_rtl emits identical manifests, RTL sources, and fpgatrain.core."""
    cfg = MLPConfig(num_layers=2, in_dim=4, hidden_dim=4, out_dim=4, p_lanes=2, batch_size=2)
    out1 = tmp_path / "rtl_a"
    out2 = tmp_path / "rtl_b"

    res1 = generate_rtl(config=cfg, output_dir=out1)
    res2 = generate_rtl(config=cfg, output_dir=out2)

    assert "fpgatrain.core" in res1["files"]
    assert res1["files"] == res2["files"]
    assert (out1 / "fpgatrain.core").read_bytes() == (out2 / "fpgatrain.core").read_bytes()

    hashes1 = {f["name"]: f["sha256"] for f in res1["manifest"]["files"]}
    hashes2 = {f["name"]: f["sha256"] for f in res2["manifest"]["files"]}
    assert hashes1 == hashes2


def test_benchmark_runner_script(tmp_path: Path) -> None:
    """Verify scripts/run_benchmarks.py produces JSON and summary files without FPGA hardware."""
    out_json = tmp_path / "bench.json"
    out_md = tmp_path / "bench.md"
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT / 'src'}{os.pathsep}{ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_benchmarks.py"),
            "--suite",
            "smoke",
            "--mode",
            "reference",
            "--passes-ref",
            "2",
            "--output-json",
            str(out_json),
            "--output-summary",
            str(out_md),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_json.exists()
    assert out_md.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data["cases"]) == 16  # smoke: 2*2*2*2 = 16


def test_verilator_benchmark_bit_exact(tmp_path: Path) -> None:
    """Verify Verilator benchmark measures cycles, throughput, memory, and matches Python."""
    if not shutil.which("verilator"):
        pytest.skip("Verilator not installed on host PATH; tested in Docker verification.")

    cases = [
        BenchmarkCase(num_layers=1, batch_size=1, p_lanes=1, use_momentum=False, replay_en=False),
        BenchmarkCase(num_layers=2, batch_size=2, p_lanes=4, use_momentum=True, replay_en=True),
    ]
    res_list = [
        run_benchmark_case(
            c.to_mlp_config(),
            name=c.name,
            passes_ref=3,
            passes_sim=3,
            use_momentum=c.use_momentum,
            replay_en=c.replay_en,
            mode="verilator",
            build_root=tmp_path / "verilator_bench",
        )
        for c in cases
    ]
    for r in res_list:
        sim = r.simulation
        tim = r.timing
        mem = r.memory_footprint
        assert sim["sim_executed"] is True
        assert sim["cycles_per_pass"] > 0
        assert sim["cycles_per_sample"] > 0.0
        assert sim["cycles_per_param_update"] > 0.0
        assert sim["rtl_projected_predictions_per_sec_at_100mhz"] > 0.0
        assert sim["rtl_projected_passes_per_sec_at_100mhz"] > 0.0
        assert tim["verilator_sim_runtime_s"] > 0.0
        assert tim["sim_predictions_per_sec"] > 0.0
        assert tim["sim_passes_per_sec"] > 0.0
        assert mem["verilator_binary_bytes"] > 0
        assert sim["bit_exact_match"] is True


def test_fusesoc_targets_verilator(tmp_path: Path) -> None:
    """Verify FuseSoC core inspects and runs lint and sim targets under Verilator."""
    if not shutil.which("fusesoc") or not shutil.which("verilator"):
        pytest.skip("fusesoc/verilator not installed on host PATH; tested in Docker verification.")

    show_proc = subprocess.run(
        ["fusesoc", "--cores-root", str(ROOT), "core", "show", "fpgatrain:lib:ft_cores"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "fpgatrain:lib:ft_cores:0.1.0" in show_proc.stdout
    for tgt in ("default", "lint", "sim", "synth"):
        assert tgt in show_proc.stdout

    subprocess.run(
        [
            "fusesoc",
            "--cores-root",
            str(ROOT),
            "run",
            "--target=lint",
            f"--work-root={tmp_path / 'fs_lint'}",
            "fpgatrain:lib:ft_cores",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    sim_proc = subprocess.run(
        [
            "fusesoc",
            "--cores-root",
            str(ROOT),
            "run",
            "--target=sim",
            f"--work-root={tmp_path / 'fs_sim'}",
            "fpgatrain:lib:ft_cores",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "FUSESOC_SIM_PASS" in sim_proc.stdout
