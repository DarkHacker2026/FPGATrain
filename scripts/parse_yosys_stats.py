# SPDX-License-Identifier: Apache-2.0
"""Parse Yosys synthesis stat logs into provenance-labeled JSON and Markdown."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

PROVENANCE = "SYNTHESIZED (Yosys), not place-and-route, not board-measured"
CELL_RE = re.compile(r"^\s+([A-Za-z0-9_]+)\s+(\d+)\s*$")


def parse_yosys_log(log_path: Path) -> dict[str, Any]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    cells: dict[str, int] = {}
    for line in text.splitlines():
        m = CELL_RE.match(line)
        if m:
            cells[m.group(1)] = int(m.group(2))

    luts = sum(v for k, v in cells.items() if k.startswith(("LUT", "SB_LUT")))
    ffs = sum(v for k, v in cells.items() if k.startswith(("FD", "SB_DFF", "TRELLIS_FF")))
    dsps = sum(v for k, v in cells.items() if "DSP" in k or "MULT" in k)
    brams = sum(v for k, v in cells.items() if "RAMB" in k or "SB_RAM" in k or "DP16KD" in k)
    return {
        "name": log_path.stem,
        "provenance": PROVENANCE,
        "lut": luts,
        "ff": ffs,
        "dsp": dsps,
        "bram": brams,
        "fmax_mhz": "NOT MEASURED (no place-and-route)",
        "power_mw": "NOT MEASURED (no board measurement)",
        "raw_cells": cells,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Parse Yosys stat logs.")
    parser.add_argument("--target", default="xilinx")
    parser.add_argument("--logs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args(argv)

    entries = [parse_yosys_log(p) for p in args.logs]
    payload = {
        "provenance": PROVENANCE,
        "target": args.target,
        "entries": entries,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        f"# Yosys Synthesis Resource Summary (`synth_{args.target}`)",
        "",
        f"> **Provenance:** `{PROVENANCE}`. Fmax and power are `NOT MEASURED`.",
        "",
        "| Config | LUT | FF | DSP | BRAM | Provenance |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for e in entries:
        lines.append(
            f"| `{e['name']}` | {e['lut']} | {e['ff']} | {e['dsp']} | {e['bram']} | "
            f"`{e['provenance']}` |"
        )
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
