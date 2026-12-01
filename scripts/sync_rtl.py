# SPDX-License-Identifier: Apache-2.0
"""Sync or verify that ``src/fpgatrain/rtl/`` matches canonical ``rtl/``."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CANONICAL_RTL = ROOT / "rtl"
PACKAGE_RTL = ROOT / "src" / "fpgatrain" / "rtl"


def _rtl_files(directory: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for ext in ("*.v", "*.vh"):
        for p in sorted(directory.glob(ext)):
            files[p.name] = p
    return files


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_sync() -> int:
    src = _rtl_files(CANONICAL_RTL)
    dst = _rtl_files(PACKAGE_RTL)

    errors: list[str] = []
    for name in sorted(set(src) | set(dst)):
        if name not in src:
            errors.append(f"Extra file in src/fpgatrain/rtl/: {name}")
        elif name not in dst:
            errors.append(f"Missing file in src/fpgatrain/rtl/: {name}")
        elif _sha256(src[name]) != _sha256(dst[name]):
            errors.append(f"Diverged RTL file: {name} (run 'python scripts/sync_rtl.py')")

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(f"sync_rtl: PASS ({len(src)} canonical RTL files match src/fpgatrain/rtl/)")
    return 0


def sync_files() -> int:
    src = _rtl_files(CANONICAL_RTL)
    dst = _rtl_files(PACKAGE_RTL)

    for extra_name in set(dst) - set(src):
        dst[extra_name].unlink()

    for name, src_path in src.items():
        shutil.copy2(src_path, PACKAGE_RTL / name)

    print(f"sync_rtl: Synced {len(src)} RTL files from rtl/ -> src/fpgatrain/rtl/")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sync or check canonical rtl/ vs src/fpgatrain/rtl/."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail with non-zero exit code if src/fpgatrain/rtl/ diverges from rtl/.",
    )
    args = parser.parse_args(argv)
    return check_sync() if args.check else sync_files()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
