# SPDX-License-Identifier: Apache-2.0
"""Phase 0 packaging, CLI, and FuseSoC manifest smoke tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

import fpgatrain

ROOT = Path(__file__).resolve().parent.parent


def test_version_exposed() -> None:
    assert isinstance(fpgatrain.__version__, str)
    assert fpgatrain.__version__.startswith("0.1.0")


def test_cli_help_and_version() -> None:
    help_proc = subprocess.run(
        [sys.executable, "-m", "fpgatrain.cli.main", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "fpgatrain" in help_proc.stdout.lower()

    ver_proc = subprocess.run(
        [sys.executable, "-m", "fpgatrain.cli.main", "version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert fpgatrain.__version__ in ver_proc.stdout


def test_fusesoc_core_manifest_valid() -> None:
    core_path = ROOT / "fpgatrain.core"
    raw = core_path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    assert lines[0].strip() == "CAPI=2:"
    data = yaml.safe_load("\n".join(lines[1:]))
    assert data["name"] == "fpgatrain:lib:ft_cores:0.1.0"
    assert "rtl" in data["filesets"]
    assert "sim" in data["targets"]
    assert "arty_a7_uart" in data["targets"]
