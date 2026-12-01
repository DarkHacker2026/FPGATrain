# SPDX-License-Identifier: Apache-2.0
"""Packaging, CLI, FuseSoC manifest, and root-model re-export tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import yaml

import fpgatrain
import model
import model.fixed_point
import model.layers
import model.losses
import model.optimizers
import model.precision_search
import model.stochastic_rounding
import model.training

ROOT = Path(__file__).resolve().parent.parent


def test_version_exposed() -> None:
    assert isinstance(fpgatrain.__version__, str)
    assert fpgatrain.__version__.startswith("0.1.0")


def test_cli_help_and_version() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT / 'src'}{os.pathsep}{ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}"
    help_proc = subprocess.run(
        [sys.executable, "-m", "fpgatrain.cli", "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "fpgatrain" in help_proc.stdout.lower()

    ver_proc = subprocess.run(
        [sys.executable, "-m", "fpgatrain.cli", "version"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert fpgatrain.__version__ in ver_proc.stdout

    ver_flag_proc = subprocess.run(
        [sys.executable, "-m", "fpgatrain.cli", "--version"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert fpgatrain.__version__ in ver_flag_proc.stdout


def test_fusesoc_core_manifest_valid() -> None:
    core_path = ROOT / "fpgatrain.core"
    raw = core_path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    assert lines[0].strip() == "CAPI=2:"
    data = yaml.safe_load("\n".join(lines[1:]))
    assert data["name"] == "fpgatrain:lib:ft_cores:0.1.0"
    assert "rtl" in data["filesets"]

    # Verify all 16 RTL modules + ft_pkg.vh exist on disk with zero missing/board files.
    rtl_entries = data["filesets"]["rtl"]["files"]
    listed_paths = [
        next(iter(item.keys())) if isinstance(item, dict) else item for item in rtl_entries
    ]
    assert "rtl/ft_pkg.vh" in listed_paths
    expected_modules = [
        "ft_lfsr",
        "ft_stoch_round",
        "ft_fx_mac",
        "ft_dense_fwd",
        "ft_relu",
        "ft_loss_grad",
        "ft_dense_bwd",
        "ft_relu_grad",
        "ft_pow2_scale",
        "ft_momentum",
        "ft_sgd_update",
        "ft_precision_ctl",
        "ft_replay_buf",
        "ft_task_gate",
        "ft_train_ctrl",
        "ft_mlp_trainer",
    ]
    for mod in expected_modules:
        assert f"rtl/{mod}.v" in listed_paths
    for rel_path in listed_paths:
        assert (ROOT / rel_path).exists(), f"Missing FuseSoC RTL source: {rel_path}"

    for tgt in ("default", "lint", "sim", "synth"):
        assert tgt in data["targets"]
        assert data["targets"][tgt]["toplevel"] == "ft_mlp_trainer"
    assert "arty_a7_uart" not in data["targets"]
    assert data["targets"]["sim"]["default_tool"] == "verilator"


def test_package_reexports_match_canonical_api() -> None:
    assert model.FixedPointConfig is fpgatrain.FixedPointConfig
    assert model.MLP is fpgatrain.MLP
    assert model.Linear is fpgatrain.Linear
    assert model.ReLU is fpgatrain.ReLU
    assert model.MSELoss is fpgatrain.MSELoss
    assert model.SoftmaxCrossEntropy is fpgatrain.SoftmaxCrossEntropy
    assert model.SGD is fpgatrain.SGD
    assert model.train is fpgatrain.train
    assert model.simulate_training is fpgatrain.simulate_training
    assert model.PrecisionSearch is fpgatrain.PrecisionSearch
    assert model.fixed_point.quantize is fpgatrain.quantize
    assert model.layers.MLP is fpgatrain.MLP
    assert model.losses.MSELoss is fpgatrain.MSELoss
    assert model.optimizers.SGD is fpgatrain.SGD
    assert model.training.train_step is fpgatrain.train_step
    assert model.stochastic_rounding.LfsrPrng is fpgatrain.LfsrPrng
    assert model.precision_search.PrecisionSearch is fpgatrain.PrecisionSearch
