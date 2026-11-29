# SPDX-License-Identifier: Apache-2.0
"""Tests for Phase 3 Part 1 Public API: imports, defaults, execution, manifest, and validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import fpgatrain
from fpgatrain import (
    FixedPointConfig,
    MLPConfig,
    TrainResult,
    evaluate_mlp,
    generate_rtl,
    run_simulation,
    train_mlp,
)
from fpgatrain.api import MLP_CONFIG_JSON_SCHEMA, validate_config_dict


def test_public_api_imports() -> None:
    """Verify all required Phase 3 public API symbols are exported from root and api modules."""
    assert fpgatrain.FixedPointConfig is FixedPointConfig
    assert fpgatrain.MLPConfig is MLPConfig
    assert fpgatrain.TrainResult is TrainResult
    assert fpgatrain.train_mlp is train_mlp
    assert fpgatrain.evaluate_mlp is evaluate_mlp
    assert fpgatrain.generate_rtl is generate_rtl
    assert fpgatrain.run_simulation is run_simulation


def test_default_configuration() -> None:
    """Verify default MLPConfig matches the promoted v0.1 hardware configuration."""
    cfg = MLPConfig()
    cfg.validate()

    assert cfg.num_layers == 2
    assert cfg.in_dim == 4
    assert cfg.hidden_dim == 4
    assert cfg.out_dim == 3
    assert cfg.p_lanes == 1
    assert cfg.batch_size == 1

    assert cfg.act_width == 16
    assert cfg.act_frac == 10
    assert cfg.weight_width == 16
    assert cfg.weight_frac == 10
    assert cfg.grad_width == 16
    assert cfg.grad_frac == 12
    assert cfg.acc_width == 38
    assert cfg.acc_frac_fwd == 20
    assert cfg.acc_frac_bwd == 22
    assert cfg.opt_state_width == 22
    assert cfg.opt_state_frac == 14
    assert cfg.loss_width == 16
    assert cfg.loss_frac == 10

    assert cfg.use_bias is True
    assert cfg.scale_2x is True
    assert cfg.lr_shift == -7
    assert cfg.momentum_shift == 1
    assert cfg.rounding == "stochastic"
    assert cfg.saturation is True
    assert cfg.use_momentum is True
    assert cfg.adapt_enable is False

    assert cfg.replay_depth == 16
    assert cfg.sample_width == 16
    assert cfg.lfsr_width == 16
    assert cfg.seed == 0xA5A5

    fp = cfg.fixed_point
    assert isinstance(fp, FixedPointConfig)
    assert fp.act_width == 16
    assert fp.weight_width == 16


def test_json_schema_validation() -> None:
    """Verify schema validation enforces constraints and catches invalid configs."""
    assert isinstance(MLP_CONFIG_JSON_SCHEMA, dict)
    assert MLP_CONFIG_JSON_SCHEMA["type"] == "object"

    valid_dict = MLPConfig().to_dict()
    validate_config_dict(valid_dict)
    cfg = MLPConfig.from_dict(valid_dict)
    assert cfg.num_layers == 2

    # Invalid num_layers
    with pytest.raises(ValueError, match="num_layers must be 1 or 2"):
        validate_config_dict({"num_layers": 3})

    # Invalid dimension < 1
    with pytest.raises(ValueError, match="in_dim must be an integer >= 1"):
        validate_config_dict({"in_dim": 0})

    # Invalid p_lanes > out_dim
    with pytest.raises(ValueError, match="p_lanes must be in"):
        validate_config_dict({"p_lanes": 5, "out_dim": 3})

    # Invalid LFSR width
    with pytest.raises(ValueError, match="lfsr_width must be in"):
        validate_config_dict({"lfsr_width": 10})

    # Invalid seed == 0
    with pytest.raises(ValueError, match="seed must be non-zero"):
        validate_config_dict({"seed": 0})

    # Invalid rounding mode
    with pytest.raises(ValueError, match="rounding must be"):
        validate_config_dict({"rounding": "bad_rounding"})

    # Non-dictionary input
    with pytest.raises(ValueError, match="Configuration must be a dictionary"):
        validate_config_dict(["not", "a", "dict"])  # type: ignore[arg-type]


def test_training_reference_execution() -> None:
    """Verify training reference executes deterministically and returns serializable results."""
    cfg = MLPConfig()
    res = train_mlp(config=cfg, steps=3, backend="reference")

    assert isinstance(res, TrainResult)
    assert res.steps_run == 3
    assert len(res.loss_history) == 3
    assert res.final_loss >= 0.0
    assert isinstance(res.flags, dict)
    assert "fwd_sat_flag" in res.flags
    assert len(res.weights["w0"]) == 4  # hidden_dim
    assert len(res.weights["w0"][0]) == 4  # in_dim
    assert len(res.weights["w1"]) == 3  # out_dim
    assert len(res.weights["w1"][0]) == 4  # hidden_dim

    # Test serialization roundtrip
    d = res.to_dict()
    assert d["steps_run"] == 3
    assert "weights" in d
    assert "biases" in d
    json_str = res.to_json()
    loaded = json.loads(json_str)
    assert loaded["steps_run"] == 3


def test_deterministic_output() -> None:
    """Verify bit-exact reproducibility across multiple reference training runs."""
    cfg = MLPConfig()
    res1 = train_mlp(config=cfg, steps=4, backend="reference", seed=0x1234)
    res2 = train_mlp(config=cfg, steps=4, backend="reference", seed=0x1234)

    assert res1.loss_history == res2.loss_history
    assert res1.final_loss == res2.final_loss
    assert res1.weights == res2.weights
    assert res1.biases == res2.biases
    assert res1.predictions == res2.predictions
    assert res1.flags == res2.flags


def test_evaluation_reference_execution() -> None:
    """Verify forward evaluation calculates predictions and optional losses."""
    cfg = MLPConfig()
    inputs = [[100, 200, -100, -200], [50, -50, 150, -150]]
    targets = [[10, 20, 30], [0, 0, 0]]

    eval_res = evaluate_mlp(config=cfg, inputs=inputs, targets=targets)
    assert eval_res["sample_count"] == 2
    assert len(eval_res["predictions"]) == 2
    assert len(eval_res["predictions"][0]) == 3  # out_dim
    assert len(eval_res["losses"]) == 2
    assert all(loss >= 0.0 for loss in eval_res["losses"])


def test_rtl_generation_manifest(tmp_path: Path) -> None:
    """Verify generate_rtl produces complete RTL package and valid manifest."""
    cfg = MLPConfig(num_layers=2, in_dim=4, hidden_dim=4, out_dim=3)
    out_dir = tmp_path / "rtl_output"

    res = generate_rtl(config=cfg, output_dir=out_dir)
    assert res["status"] == "SUCCESS"
    manifest_p = out_dir / "manifest.json"
    assert manifest_p.exists()

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert manifest["top_module"] == "ft_mlp_trainer"
    assert manifest["parameters"]["IN_DIM"] == 4
    assert manifest["parameters"]["OUT_DIM"] == 3
    assert len(manifest["files"]) >= 16

    # Verify SHA256 of each generated file matches manifest
    for file_info in manifest["files"]:
        fpath = Path(file_info["path"])
        assert fpath.exists()
        calc_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert calc_sha == file_info["sha256"]
