# SPDX-License-Identifier: Apache-2.0
"""CLI train smoke test with offline synthetic IDX dataset fixture."""

from __future__ import annotations

import gzip
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _write_synthetic_mnist_idx(root: Path, n_train: int = 32, n_test: int = 16) -> None:
    raw = root / "MNIST" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)

    for prefix, count in (("train", n_train), ("t10k", n_test)):
        imgs = rng.integers(0, 256, size=(count, 28, 28), dtype=np.uint8)
        lbls = rng.integers(0, 10, size=(count,), dtype=np.uint8)
        with gzip.open(raw / f"{prefix}-images-idx3-ubyte.gz", "wb") as f:
            f.write(struct.pack(">IIII", 2051, count, 28, 28))
            f.write(imgs.tobytes())
        with gzip.open(raw / f"{prefix}-labels-idx1-ubyte.gz", "wb") as f:
            f.write(struct.pack(">II", 2049, count))
            f.write(lbls.tobytes())


def test_cli_train_smoke(tmp_path: Path) -> None:
    _write_synthetic_mnist_idx(tmp_path)
    cfg_path = ROOT / "examples" / "mnist_mlp" / "mnist_mlp.yaml"
    env = os.environ.copy()
    env["FPGATRAIN_DATA_DIR"] = str(tmp_path)
    env["PYTHONPATH"] = f"{ROOT / 'src'}{os.pathsep}{env.get('PYTHONPATH', '')}"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "fpgatrain.cli.main",
            "train",
            "--config",
            str(cfg_path),
            "--backend",
            "simulation",
            "--steps",
            "2",
            "--train-samples",
            "16",
            "--val-samples",
            "8",
            "--test-samples",
            "16",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "SMOKE-SCALE DIAGNOSTIC ONLY" in proc.stdout
    assert "steps=2" in proc.stdout
