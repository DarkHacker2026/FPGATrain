# SPDX-License-Identifier: Apache-2.0
"""Validate LICENSE files and SPDX-License-Identifier headers across source files."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PYTHON_DIRS = ["src", "model", "scripts", "tests", "tb"]
RTL_DIRS = ["rtl", "examples"]


def main() -> int:
    errors: list[str] = []

    required_files = [
        ROOT / "LICENSE",
        ROOT / "LICENSES" / "LICENSE-Apache-2.0.txt",
        ROOT / "LICENSES" / "LICENSE-CERN-OHL-P-2.0.txt",
    ]
    for f in required_files:
        if not f.exists() or f.stat().st_size < 100:
            errors.append(f"Missing or incomplete license file: {f.relative_to(ROOT)}")

    py_checked = 0
    for d in PYTHON_DIRS:
        base = ROOT / d
        if not base.exists():
            continue
        for py_file in base.rglob("*.py"):
            py_checked += 1
            head = "\n".join(py_file.read_text(encoding="utf-8").splitlines()[:5])
            if "SPDX-License-Identifier: Apache-2.0" not in head:
                errors.append(
                    f"Missing Apache-2.0 SPDX header: {py_file.relative_to(ROOT)}"
                )

    rtl_checked = 0
    for d in RTL_DIRS:
        base = ROOT / d
        if not base.exists():
            continue
        for ext in ("*.v", "*.vh"):
            for rtl_file in base.rglob(ext):
                rtl_checked += 1
                head = "\n".join(rtl_file.read_text(encoding="utf-8").splitlines()[:5])
                if "SPDX-License-Identifier: CERN-OHL-P-2.0" not in head:
                    errors.append(
                        f"Missing CERN-OHL-P-2.0 SPDX header: {rtl_file.relative_to(ROOT)}"
                    )

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(f"check_licenses: PASS (py={py_checked}, rtl={rtl_checked})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
