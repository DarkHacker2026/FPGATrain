# SPDX-License-Identifier: Apache-2.0
"""Execute FPGATrain benchmark sweep across reference and Verilator RTL simulation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fpgatrain.benchmarks import (
    BenchmarkCase,
    default_matrix_cases,
    format_benchmark_summary,
    run_benchmark_suite,
)


def _parse_int_list(raw: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in raw.split(",") if item.strip())


def _parse_bool_list(raw: str) -> tuple[bool, ...]:
    out: list[bool] = []
    for item in raw.split(","):
        s = item.strip().lower()
        if not s:
            continue
        if s in ("1", "true", "yes"):
            out.append(True)
        elif s in ("0", "false", "no"):
            out.append(False)
        else:
            raise argparse.ArgumentTypeError(f"Invalid boolean flag '{item}'")
    return tuple(out)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run FPGATrain Python reference & Verilator RTL benchmark suite."
    )
    parser.add_argument(
        "--suite",
        choices=("matrix", "smoke"),
        default="matrix",
        help="Preset matrix (full 72 configs) or small smoke subset.",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "verilator", "reference"),
        default="auto",
        help="Execution mode ('auto', 'verilator', or 'reference').",
    )
    parser.add_argument(
        "--num-layers",
        default=None,
        help="Comma-separated NUM_LAYERS values (default: 1,2 for matrix; 2 for smoke).",
    )
    parser.add_argument(
        "--batch-sizes",
        default=None,
        help="Comma-separated BATCH_SIZE values (default: 1,2,4 for matrix; 1,2 for smoke).",
    )
    parser.add_argument(
        "--p-lanes",
        default=None,
        help="Comma-separated P values (default: 1,2,4 for matrix; 1,2 for smoke).",
    )
    parser.add_argument(
        "--use-momentum", default="0,1", help="Comma-separated USE_MOMENTUM values."
    )
    parser.add_argument("--replay-en", default="0,1", help="Comma-separated REPLAY_EN values.")
    parser.add_argument("--in-dim", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=4)
    parser.add_argument("--out-dim", type=int, default=4)
    parser.add_argument("--passes-ref", type=int, default=16)
    parser.add_argument("--passes-sim", type=int, default=16)
    parser.add_argument("--seed", type=lambda x: int(x, 0), default=0xA5A5)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("docs/artifacts/phase3/benchmark_matrix.json"),
    )
    parser.add_argument(
        "--output-summary",
        type=Path,
        default=Path("docs/artifacts/phase3/benchmark_summary.md"),
    )
    parser.add_argument("--build-root", type=Path, default=Path("sim_build/bench"))
    parser.add_argument("--clean-build", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    num_layers_list = (
        _parse_int_list(args.num_layers)
        if args.num_layers is not None
        else ((2,) if args.suite == "smoke" else (1, 2))
    )
    batch_sizes = (
        _parse_int_list(args.batch_sizes)
        if args.batch_sizes is not None
        else ((1, 2) if args.suite == "smoke" else (1, 2, 4))
    )
    p_lanes_list = (
        _parse_int_list(args.p_lanes)
        if args.p_lanes is not None
        else ((1, 2) if args.suite == "smoke" else (1, 2, 4))
    )
    cases: list[BenchmarkCase] = default_matrix_cases(
        num_layers_list=num_layers_list,
        batch_sizes=batch_sizes,
        p_lanes_list=p_lanes_list,
        use_momentum_list=_parse_bool_list(args.use_momentum),
        replay_en_list=_parse_bool_list(args.replay_en),
        in_dim=args.in_dim,
        hidden_dim=args.hidden_dim,
        out_dim=args.out_dim,
        seed=args.seed,
    )

    payload = run_benchmark_suite(
        cases,
        passes_ref=args.passes_ref,
        passes_sim=args.passes_sim,
        mode=args.mode,
        build_root=args.build_root,
        clean_build=args.clean_build,
    )
    summary = format_benchmark_summary(payload)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.write_text(summary, encoding="utf-8")

    print(summary, flush=True)
    print(f"Benchmark JSON written to: {args.output_json}", flush=True)
    print(f"Benchmark summary written to: {args.output_summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
