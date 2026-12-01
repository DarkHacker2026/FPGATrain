# SPDX-License-Identifier: Apache-2.0
"""Parse Vivado synthesis/implementation reports into deterministic Markdown summaries."""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

DISCLAIMER = (
    "These are Vivado synthesis and implementation estimates. "
    "They do not constitute measured results from a programmed FPGA board."
)


@dataclass
class VivadoMetrics:
    cfg_name: str
    part: str = "xc7a100tcsg324-1"
    vivado_version: str = "NOT MEASURED (Vivado not installed/run)"
    top_module: str = "ft_mlp_trainer"
    synth_status: str = "PENDING"
    impl_status: str = "PENDING"
    synth_lut: str = "N/A"
    synth_lut_pct: str = "N/A"
    synth_ff: str = "N/A"
    synth_ff_pct: str = "N/A"
    synth_slice: str = "N/A"
    synth_bram: str = "N/A"
    synth_bram_pct: str = "N/A"
    synth_dsp: str = "N/A"
    synth_dsp_pct: str = "N/A"
    impl_lut: str = "N/A"
    impl_lut_pct: str = "N/A"
    impl_ff: str = "N/A"
    impl_ff_pct: str = "N/A"
    impl_slice: str = "N/A"
    impl_bram: str = "N/A"
    impl_bram_pct: str = "N/A"
    impl_dsp: str = "N/A"
    impl_dsp_pct: str = "N/A"
    wns_ns: str = "N/A"
    whs_ns: str = "N/A"
    total_power_w: str = "N/A"
    dynamic_power_w: str = "N/A"
    static_power_w: str = "N/A"


def _extract_util_row(text: str, label_re: str) -> tuple[str, str]:
    pattern = re.compile(
        rf"\|\s*(?:{label_re})\s*\|\s*([0-9.]+)\s*\|\s*[0-9.]+\s*\|\s*[0-9.]+\s*\|\s*[0-9.]+\s*\|\s*([0-9.<]+)\s*\|"
    )
    m = pattern.search(text)
    if m:
        return m.group(1), f"{m.group(2)}%"
    return "N/A", "N/A"


def _parse_header(text: str, metrics: VivadoMetrics) -> None:
    ver_m = re.search(r"Vivado\s+v([0-9.]+)", text)
    if ver_m:
        metrics.vivado_version = f"Vivado v{ver_m.group(1)}"
    dev_m = re.search(r"\|\s*Device\s*:\s*([^\s|]+)", text)
    if dev_m:
        metrics.part = dev_m.group(1)


def parse_config_dir(cfg_dir: Path, cfg_name: str) -> VivadoMetrics:
    m = VivadoMetrics(cfg_name=cfg_name)
    synth_util = cfg_dir / "synth_utilization.rpt"
    impl_util = cfg_dir / "impl_utilization.rpt"
    impl_timing = cfg_dir / "impl_timing.rpt"
    synth_timing = cfg_dir / "synth_timing.rpt"
    impl_power = cfg_dir / "impl_power.rpt"
    synth_power = cfg_dir / "synth_power.rpt"

    if synth_util.exists():
        txt = synth_util.read_text(encoding="utf-8", errors="replace")
        _parse_header(txt, m)
        m.synth_status = "SYNTHESIZED (Vivado)"
        m.synth_lut, m.synth_lut_pct = _extract_util_row(txt, r"Slice LUTs\*?")
        m.synth_ff, m.synth_ff_pct = _extract_util_row(txt, r"Slice Registers")
        m.synth_slice, _ = _extract_util_row(txt, r"Slice\b")
        m.synth_bram, m.synth_bram_pct = _extract_util_row(txt, r"Block RAM Tile")
        m.synth_dsp, m.synth_dsp_pct = _extract_util_row(txt, r"DSPs")

    if impl_util.exists():
        txt = impl_util.read_text(encoding="utf-8", errors="replace")
        _parse_header(txt, m)
        m.impl_status = "IMPLEMENTED (Vivado)"
        m.impl_lut, m.impl_lut_pct = _extract_util_row(txt, r"Slice LUTs\*?")
        m.impl_ff, m.impl_ff_pct = _extract_util_row(txt, r"Slice Registers")
        m.impl_slice, _ = _extract_util_row(txt, r"Slice\b")
        m.impl_bram, m.impl_bram_pct = _extract_util_row(txt, r"Block RAM Tile")
        m.impl_dsp, m.impl_dsp_pct = _extract_util_row(txt, r"DSPs")

    t_file = impl_timing if impl_timing.exists() else synth_timing
    if t_file.exists():
        t_txt = t_file.read_text(encoding="utf-8", errors="replace")
        tm = re.search(
            r"Design Timing Summary.*?^\s*([-0-9.]+)\s+[-0-9.]+\s+\d+\s+\d+\s+([-0-9.]+)",
            t_txt,
            re.MULTILINE | re.DOTALL,
        )
        if tm:
            m.wns_ns = tm.group(1)
            m.whs_ns = tm.group(2)

    p_file = impl_power if impl_power.exists() else synth_power
    if p_file.exists():
        p_txt = p_file.read_text(encoding="utf-8", errors="replace")
        tot = re.search(r"Total On-Chip Power \(W\)\s*\|\s*([0-9.]+)", p_txt)
        dyn = re.search(r"Dynamic \(W\)\s*\|\s*([0-9.]+)", p_txt)
        sta = re.search(r"Device Static \(W\)\s*\|\s*([0-9.]+)", p_txt)
        if tot:
            m.total_power_w = tot.group(1)
        if dyn:
            m.dynamic_power_w = dyn.group(1)
        if sta:
            m.static_power_w = sta.group(1)

    return m


def render_markdown(rows: list[VivadoMetrics], reports_root: Path) -> str:
    ver = rows[0].vivado_version if rows else "NOT MEASURED"
    part = rows[0].part if rows else "xc7a100tcsg324-1"
    lines = [
        "# Vivado Synthesis & Implementation Results",
        "",
        f"> **Disclaimer:** {DISCLAIMER}",
        "",
        f"- **Vivado Version:** `{ver}`",
        f"- **Target FPGA Part:** `{part}`",
        "- **Top Module:** `ft_mlp_trainer`",
        "- **Generic Clock Constraint:** `10.000 ns` (`100 MHz`) on `clk` (no board XDC)",
        "",
        "## Configuration Parameters",
        "",
        "| Config | NUM_LAYERS | IN_DIM | HIDDEN_DIM | OUT_DIM | P | BATCH_SIZE | Fixed-Point |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
        "| `small_regression` | 2 | 4 | 4 | 3 | 1 | 1 | `16-bit act/w/grad/loss, 38-bit acc` |",
        "| `mnist_scale` | 2 | 784 | 128 | 10 | 1 | 1 | `16-bit act/w/grad/loss, 38-bit acc` |",
        "",
        "## Synthesis Resource Estimates (`synth_design`)",
        "",
        "| Config | Status | LUTs | FF | Slice | BRAM | DSP |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r.cfg_name}` | `{r.synth_status}` | {r.synth_lut} ({r.synth_lut_pct}) | "
            f"{r.synth_ff} ({r.synth_ff_pct}) | {r.synth_slice} | "
            f"{r.synth_bram} ({r.synth_bram_pct}) | {r.synth_dsp} ({r.synth_dsp_pct}) |"
        )

    lines.extend(
        [
            "",
            "## Post-Implementation Resource Estimates (`opt/place/route_design`)",
            "",
            "| Config | Status | LUTs | FF | Slice | BRAM | DSP |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        lines.append(
            f"| `{r.cfg_name}` | `{r.impl_status}` | {r.impl_lut} ({r.impl_lut_pct}) | "
            f"{r.impl_ff} ({r.impl_ff_pct}) | {r.impl_slice} | "
            f"{r.impl_bram} ({r.impl_bram_pct}) | {r.impl_dsp} ({r.impl_dsp_pct}) |"
        )

    lines.extend(
        [
            "",
            "## Timing Estimates (100 MHz Generic Clock)",
            "",
            "| Config | WNS (ns) | WHS (ns) |",
            "|---|---:|---:|",
        ]
    )
    for r in rows:
        lines.append(f"| `{r.cfg_name}` | {r.wns_ns} | {r.whs_ns} |")

    lines.extend(
        [
            "",
            "## Power Estimates (Vivado `report_power`)",
            "",
            "| Config | Total On-Chip (W) | Dynamic (W) | Static (W) |",
            "|---|---:|---:|---:|",
        ]
    )
    for r in rows:
        lines.append(
            f"| `{r.cfg_name}` | {r.total_power_w} | {r.dynamic_power_w} | {r.static_power_w} |"
        )

    lines.extend(
        [
            "",
            "## Raw Report Directories",
            "",
            f"- Small regression: `{reports_root.as_posix()}/small_regression/`",
            f"- MNIST-scale: `{reports_root.as_posix()}/mnist_scale/`",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect Vivado synthesis/impl reports.")
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/vivado"))
    parser.add_argument("--summary-out", type=Path, default=Path("reports/vivado/summary.md"))
    parser.add_argument("--docs-out", type=Path, default=Path("docs/vivado_results.md"))
    args = parser.parse_args(argv)

    configs = ["small_regression", "mnist_scale"]
    rows = [parse_config_dir(args.reports_dir / name, name) for name in configs]
    md = render_markdown(rows, args.reports_dir)

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(md, encoding="utf-8")
    args.docs_out.parent.mkdir(parents=True, exist_ok=True)
    args.docs_out.write_text(md, encoding="utf-8")
    print(f"collect_reports: wrote {args.summary_out} and {args.docs_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
