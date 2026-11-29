# SPDX-License-Identifier: Apache-2.0
"""Validate documentation presence, internal links, and required Phase 0 sections."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_DOCS = [
    "README.md",
    "docs/index.md",
    "docs/quickstart.md",
    "docs/architecture.md",
    "docs/fixed_point_spec.md",
    "docs/rtl_reference.md",
    "docs/python_api.md",
    "docs/verification.md",
    "docs/deployment.md",
    "docs/benchmarks.md",
    "docs/results.md",
    "docs/related_work.md",
    "docs/roadmap.md",
    "docs/CONTRIBUTING.md",
    "docs/DECISIONS.md",
]

REQUIRED_RELATED_WORKS = [
    "EILE",
    "CNN",
    "GRU",
    "hls4ml",
    "FINN",
    "OpenEye",
    "DNN+NeuroSim",
    "TinyCL",
    "Incremental-Training",
    "Stochastic-Rounding",
]

REQUIRED_DECISION_IDS = [f"D-{i:03d}" for i in range(1, 11)]

LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def check_links(md_path: Path) -> list[str]:
    errors: list[str] = []
    text = md_path.read_text(encoding="utf-8")
    for match in LINK_RE.finditer(text):
        target = match.group(1).strip()
        if not target or target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        rel = target.split("#", 1)[0]
        if not rel:
            continue
        resolved = (md_path.parent / rel).resolve()
        if not resolved.exists():
            errors.append(f"{md_path.relative_to(ROOT)}: broken link '{target}'")
    return errors


def main() -> int:
    errors: list[str] = []

    for rel in REQUIRED_DOCS:
        p = ROOT / rel
        if not p.exists():
            errors.append(f"Missing required doc: {rel}")
        elif p.stat().st_size == 0:
            errors.append(f"Empty doc: {rel}")
        else:
            errors.extend(check_links(p))

    rw_path = ROOT / "docs" / "related_work.md"
    if rw_path.exists():
        rw_text = rw_path.read_text(encoding="utf-8")
        for col in [
            "Work",
            "Training support",
            "Hardware description",
            "Verification",
            "Precision",
            "Continual learning",
            "What it lacks",
            "FPGATrain difference",
        ]:
            if col not in rw_text:
                errors.append(f"docs/related_work.md missing column '{col}'")
        for work in REQUIRED_RELATED_WORKS:
            if work not in rw_text:
                errors.append(f"docs/related_work.md missing prior work '{work}'")

    dec_path = ROOT / "docs" / "DECISIONS.md"
    if dec_path.exists():
        dec_text = dec_path.read_text(encoding="utf-8")
        for did in REQUIRED_DECISION_IDS:
            if did not in dec_text:
                errors.append(f"docs/DECISIONS.md missing decision '{did}'")

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(f"check_docs: PASS ({len(REQUIRED_DOCS)} docs verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
