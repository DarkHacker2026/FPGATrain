# SPDX-License-Identifier: Apache-2.0
"""Comprehensive tests for hardware runtime abstraction (Python and Verilator backends)."""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from fpgatrain import MLPConfig
from fpgatrain.reference.trainer import MlpTrainerRef
from fpgatrain.runtime import Runtime, SimulatedRuntime

ROOT = Path(__file__).resolve().parent.parent


def test_runtime_exports_and_backend_selection() -> None:
    """Verify Runtime ABC, default python backend, and invalid/fpga backend errors."""
    assert issubclass(SimulatedRuntime, Runtime)

    with SimulatedRuntime() as rt:
        assert rt.backend == "python"
        assert rt.config.num_layers == 2

    with pytest.raises(NotImplementedError, match="Hardware FPGA backend is not implemented"):
        SimulatedRuntime(backend="fpga")

    with pytest.raises(ValueError, match="Unsupported backend"):
        SimulatedRuntime(backend="invalid_backend")


def test_runtime_config_validation() -> None:
    """Verify invalid configuration fails cleanly on SimulatedRuntime construction."""
    with pytest.raises(ValueError, match="num_layers must be 1 or 2"):
        SimulatedRuntime({"num_layers": 3})

    with pytest.raises(ValueError, match="seed must be non-zero"):
        SimulatedRuntime({"seed": 0})


def test_python_runtime_train_predict_load_reset() -> None:
    """Verify Python runtime weight/bias loading, training, prediction, reset, and close."""
    cfg = MLPConfig(num_layers=2, in_dim=4, hidden_dim=4, out_dim=3, batch_size=1)
    weights = [[(o * 4 + i + 1) * 10 for i in range(4)] for o in range(4)]
    weights_l1 = [[(o * 4 + i + 1) * 5 for i in range(4)] for o in range(3)]
    biases_l0 = [10, -10, 20, -20]
    biases_l1 = [5, 0, -5]

    with SimulatedRuntime(cfg, backend="python") as rt:
        rt.load_weights({"w0": weights, "w1": weights_l1})
        rt.load_biases({"b0": biases_l0, "b1": biases_l1})

        x = [32, -16, 48, -24]
        y = [100, -50, 25]

        pred_before = rt.predict(x)
        assert isinstance(pred_before, list)
        assert len(pred_before) == 3

        res1 = rt.train(x, y)
        assert res1["backend"] == "python"
        assert res1["cycles"] is None
        assert res1["predictions"] == [pred_before]
        assert len(res1["losses"]) == 1
        assert res1["flags"]["error"] is False

        # Reset must restore exact initial state
        rt.reset()
        rt.load_weights({"w0": weights, "w1": weights_l1})
        rt.load_biases({"b0": biases_l0, "b1": biases_l1})
        res2 = rt.train(x, y)
        assert res1["predictions"] == res2["predictions"]
        assert res1["losses_q"] == res2["losses_q"]
        assert res1["weights"] == res2["weights"]
        assert res1["biases"] == res2["biases"]

    with pytest.raises(RuntimeError, match="closed"):
        rt.predict(x)


def test_runtime_determinism_python() -> None:
    """Verify two independent Python runtime instances produce identical results."""
    cfg = MLPConfig()
    x = [16, 32, -16, -32]
    y = [64, -64, 0]

    with SimulatedRuntime(cfg, backend="python") as rt1:
        r1 = rt1.train(x, y)
    with SimulatedRuntime(cfg, backend="python") as rt2:
        r2 = rt2.train(x, y)

    assert r1 == r2


def test_runtime_cli_integration(tmp_path: Path) -> None:
    """Verify CLI train and evaluate commands align with SimulatedRuntime."""
    cfg = MLPConfig()
    cfg_path = tmp_path / "cfg.json"
    cfg.to_json(cfg_path)
    out_path = tmp_path / "train_out.json"

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT / 'src'}{os.pathsep}{ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "fpgatrain.cli",
            "train",
            "--config",
            str(cfg_path),
            "--output",
            str(out_path),
            "--steps",
            "2",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    cli_data = json.loads(out_path.read_text(encoding="utf-8"))
    assert cli_data["steps_run"] == 2
    assert cli_data["backend"] == "reference"

    # Compare against SimulatedRuntime on the exact same first-pass synthetic sample
    x0 = [int(((i * 17) % 1024) - 512) for i in range(cfg.in_dim)]
    y0 = [int(((o * 23) % 512) - 256) for o in range(cfg.out_dim)]
    with SimulatedRuntime(cfg, backend="python") as rt:
        r0 = rt.train(x0, y0)
    assert r0["predictions"][0] == cli_data["predictions"][0]


def test_verilator_runtime_train_predict_and_reset(tmp_path: Path) -> None:
    """Verify Verilator runtime training, prediction, loading, and reset match Python."""
    if not shutil.which("verilator"):
        pytest.skip("Verilator not installed on host PATH; tested in Docker verification.")

    cfg = MLPConfig(num_layers=2, in_dim=4, hidden_dim=4, out_dim=3, batch_size=1)
    flat_w = [((a * 37 + 13) % 256) - 128 for a in range(28)]
    flat_b = [((a * 19 + 7) % 128) - 64 for a in range(7)]
    x = [40, -20, 60, -30]
    y = [80, -40, 20]

    with (
        SimulatedRuntime(cfg, backend="python") as rt_py,
        SimulatedRuntime(cfg, backend="verilator", build_root=tmp_path / "rt_v") as rt_v,
    ):
        rt_py.load_weights(flat_w)
        rt_py.load_biases(flat_b)
        rt_v.load_weights(flat_w)
        rt_v.load_biases(flat_b)

        p_py = rt_py.predict(x)
        p_v = rt_v.predict(x)
        assert p_py == p_v

        r_py = rt_py.train(x, y)
        r_v = rt_v.train(x, y)
        assert r_v["backend"] == "verilator"
        assert r_v["cycles"] > 0
        assert r_v["predictions"] == r_py["predictions"]
        assert r_v["losses_q"] == r_py["losses_q"]
        assert r_v["weights"] == r_py["weights"]
        assert r_v["biases"] == r_py["biases"]

        # Reset and replay must match initial pass
        rt_v.reset()
        rt_v.load_weights(flat_w)
        rt_v.load_biases(flat_b)
        r_v2 = rt_v.train(x, y)
        assert r_v2["predictions"] == r_v["predictions"]
        assert r_v2["losses_q"] == r_v["losses_q"]


def test_randomized_1000_runtime_comparisons_python() -> None:
    """Run 1,000 randomized end-to-end comparisons for Python runtime vs MlpTrainerRef."""
    cfg = MLPConfig(num_layers=2, in_dim=4, hidden_dim=4, out_dim=3, batch_size=1)
    rng = random.Random(20261201)

    ref = MlpTrainerRef(
        num_layers=cfg.num_layers,
        in_dim=cfg.in_dim,
        hidden_dim=cfg.hidden_dim,
        out_dim=cfg.out_dim,
        p_lanes=cfg.p_lanes,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
    )
    ref.configure(
        freeze=False,
        task_id=0,
        adapt_en=cfg.adapt_enable,
        replay_en=False,
        use_momentum=cfg.use_momentum,
    )
    flat_w = [rng.randint(-128, 127) for _ in range(ref.total_weights)]
    flat_b = [rng.randint(-64, 63) for _ in range(ref.total_biases)]
    for a, v in enumerate(flat_w):
        ref.write_weight(a, v)
    for a, v in enumerate(flat_b):
        ref.write_bias(a, v)

    with SimulatedRuntime(cfg, backend="python") as rt:
        rt.load_weights(flat_w)
        rt.load_biases(flat_b)

        for _ in range(1000):
            x = [rng.randint(-256, 255) for _ in range(cfg.in_dim)]
            y = [rng.randint(-256, 255) for _ in range(cfg.out_dim)]
            r_ref = ref.run_pass([(x, y)])
            r_rt = rt.train(x, y)
            assert r_rt["predictions"] == r_ref["preds"]
            assert r_rt["losses_q"] == r_ref["losses"]
            assert r_rt["flags"]["error"] == r_ref["error"]


def test_randomized_1000_runtime_comparisons_verilator(tmp_path: Path) -> None:
    """Run 1,000 randomized end-to-end comparisons for Verilator runtime vs Python reference."""
    if not shutil.which("verilator"):
        pytest.skip("Verilator not installed on host PATH; tested in Docker verification.")

    cfg = MLPConfig(num_layers=2, in_dim=4, hidden_dim=4, out_dim=3, batch_size=1)
    rng = random.Random(20261202)
    flat_w = [rng.randint(-128, 127) for _ in range(28)]
    flat_b = [rng.randint(-64, 63) for _ in range(7)]

    with (
        SimulatedRuntime(cfg, backend="python") as rt_py,
        SimulatedRuntime(cfg, backend="verilator", build_root=tmp_path / "rt_1k") as rt_v,
    ):
        rt_py.load_weights(flat_w)
        rt_py.load_biases(flat_b)
        rt_v.load_weights(flat_w)
        rt_v.load_biases(flat_b)

        for _ in range(1000):
            x = [rng.randint(-256, 255) for _ in range(cfg.in_dim)]
            y = [rng.randint(-256, 255) for _ in range(cfg.out_dim)]
            r_py = rt_py.train(x, y)
            r_v = rt_v.train(x, y)
            assert r_v["predictions"] == r_py["predictions"]
            assert r_v["losses_q"] == r_py["losses_q"]
            assert r_v["flags"]["error"] == r_py["flags"]["error"]
