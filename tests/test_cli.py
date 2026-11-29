# SPDX-License-Identifier: Apache-2.0
"""Comprehensive CLI test suite for commands, options, and error handling."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import fpgatrain
from fpgatrain import MLPConfig

ROOT = Path(__file__).resolve().parent.parent


def _run_cli(args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT / 'src'}{os.pathsep}{ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}"
    return subprocess.run(
        [sys.executable, "-m", "fpgatrain.cli"] + args,
        capture_output=True,
        text=True,
        env=env,
        check=check,
    )


@pytest.fixture
def sample_config(tmp_path: Path) -> Path:
    cfg = MLPConfig()
    cfg_path = tmp_path / "config.json"
    cfg.to_json(cfg_path)
    return cfg_path


def test_cli_help() -> None:
    """Verify fpgatrain --help prints usage and exits cleanly."""
    proc = _run_cli(["--help"])
    assert "fpgatrain" in proc.stdout.lower()
    for cmd in ("train", "evaluate", "generate-rtl", "simulate", "benchmark", "version"):
        assert cmd in proc.stdout


def test_cli_version() -> None:
    """Verify both --version flag and version subcommand output the installed version string."""
    proc_flag = _run_cli(["--version"])
    assert fpgatrain.__version__ in proc_flag.stdout

    proc_cmd = _run_cli(["version"])
    assert fpgatrain.__version__ in proc_cmd.stdout


def test_cli_train_command(tmp_path: Path, sample_config: Path) -> None:
    """Verify fpgatrain train writes serializable results matching schema."""
    output_path = tmp_path / "results.json"
    proc = _run_cli(
        [
            "train",
            "--config",
            str(sample_config),
            "--output",
            str(output_path),
            "--steps",
            "2",
        ]
    )
    assert "Training complete: steps=2" in proc.stdout
    assert output_path.exists()

    data = json.loads(output_path.read_text(encoding="utf-8"))
    assert data["steps_run"] == 2
    assert len(data["loss_history"]) == 2
    assert "weights" in data
    assert "biases" in data


def test_cli_evaluate_command(tmp_path: Path, sample_config: Path) -> None:
    """Verify fpgatrain evaluate accepts input JSON and produces predictions."""
    input_path = tmp_path / "input.json"
    input_data = {
        "inputs": [
            [10, 20, 30, 40],
            [-10, -20, -30, -40],
        ],
        "targets": [
            [5, 10, 15],
            [-5, -10, -15],
        ],
    }
    input_path.write_text(json.dumps(input_data), encoding="utf-8")
    output_path = tmp_path / "predictions.json"

    proc = _run_cli(
        [
            "evaluate",
            "--config",
            str(sample_config),
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ]
    )
    assert "Evaluation complete: evaluated 2 samples" in proc.stdout
    assert output_path.exists()

    data = json.loads(output_path.read_text(encoding="utf-8"))
    assert data["sample_count"] == 2
    assert len(data["predictions"]) == 2
    assert len(data["predictions"][0]) == 3


def test_cli_generate_rtl_command(tmp_path: Path, sample_config: Path) -> None:
    """Verify fpgatrain generate-rtl generates RTL bundle and manifest."""
    rtl_dir = tmp_path / "generated_rtl"
    proc = _run_cli(
        [
            "generate-rtl",
            "--config",
            str(sample_config),
            "--output",
            str(rtl_dir),
        ]
    )
    assert "RTL package generated" in proc.stdout
    assert (rtl_dir / "manifest.json").exists()
    assert (rtl_dir / "ft_mlp_trainer.v").exists()


def test_cli_benchmark_command(tmp_path: Path, sample_config: Path) -> None:
    """Verify fpgatrain benchmark computes throughput and latency metrics."""
    output_path = tmp_path / "benchmark.json"
    proc = _run_cli(
        [
            "benchmark",
            "--config",
            str(sample_config),
            "--output",
            str(output_path),
            "--steps",
            "5",
        ]
    )
    assert "Benchmark complete:" in proc.stdout
    assert output_path.exists()

    data = json.loads(output_path.read_text(encoding="utf-8"))
    assert data["steps_run"] == 5
    assert data["samples_total"] == 5
    assert data["samples_per_sec"] > 0.0
    assert data["latency_ms_per_step"] > 0.0
    assert data["bit_exact"] is True


def test_cli_simulate_command_verilator(tmp_path: Path, sample_config: Path) -> None:
    """Verify fpgatrain simulate in Verilator mode."""
    if not shutil.which("verilator"):
        pytest.skip("Verilator not installed on host PATH; tested in Docker verification.")

    proc = _run_cli(
        [
            "simulate",
            "--config",
            str(sample_config),
            "--top",
            "ft_mlp_trainer",
            "--vec-count",
            "1",
        ]
    )
    assert "Simulation PASS: top=ft_mlp_trainer" in proc.stdout


def test_cli_error_handling(tmp_path: Path, sample_config: Path) -> None:
    """Verify CLI produces clear errors and non-zero exit codes on invalid inputs."""
    # 1. Missing config file
    proc_missing = _run_cli(
        [
            "train",
            "--config",
            str(tmp_path / "nonexistent.json"),
            "--output",
            str(tmp_path / "out.json"),
        ],
        check=False,
    )
    assert proc_missing.returncode != 0
    assert "Error:" in proc_missing.stderr
    assert "not found" in proc_missing.stderr

    # 2. Corrupt JSON config file
    corrupt_cfg = tmp_path / "corrupt.json"
    corrupt_cfg.write_text("{invalid json", encoding="utf-8")
    proc_corrupt = _run_cli(
        [
            "train",
            "--config",
            str(corrupt_cfg),
            "--output",
            str(tmp_path / "out.json"),
        ],
        check=False,
    )
    assert proc_corrupt.returncode != 0
    assert "Error:" in proc_corrupt.stderr
    assert "Invalid JSON" in proc_corrupt.stderr

    # 3. Invalid schema constraint (e.g. num_layers=4)
    invalid_param_cfg = tmp_path / "invalid_param.json"
    invalid_param_cfg.write_text(json.dumps({"num_layers": 4}), encoding="utf-8")
    proc_invalid = _run_cli(
        [
            "train",
            "--config",
            str(invalid_param_cfg),
            "--output",
            str(tmp_path / "out.json"),
        ],
        check=False,
    )
    assert proc_invalid.returncode != 0
    assert "Error:" in proc_invalid.stderr
    assert "num_layers must be 1 or 2" in proc_invalid.stderr
