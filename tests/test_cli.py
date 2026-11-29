# SPDX-License-Identifier: Apache-2.0
"""CLI train smoke test."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_cli_train_smoke() -> None:
    cfg_path = ROOT / "examples" / "mnist_mlp" / "mnist_mlp.yaml"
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
        check=True,
    )
    assert "SMOKE-SCALE DIAGNOSTIC ONLY" in proc.stdout
    assert "steps=2" in proc.stdout
