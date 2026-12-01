# SPDX-License-Identifier: Apache-2.0
"""Command-line interface for FPGATrain."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated, Any

import typer

from fpgatrain._version import __version__
from fpgatrain.api import (
    MLPConfig,
    evaluate_mlp,
    generate_rtl,
    run_simulation,
    train_mlp,
    validate_config_dict,
)
from fpgatrain.benchmarks import run_benchmark_case

app = typer.Typer(
    name="fpgatrain",
    help="Bit-exact, parameterizable low-precision neural-network training on FPGAs.",
    no_args_is_help=True,
    add_completion=False,
)


def _load_and_validate_config(config_path: Path | str) -> MLPConfig:
    p = Path(config_path)
    if not p.exists():
        raise FileNotFoundError(f"Configuration file not found: {p}")
    try:
        raw_text = p.read_text(encoding="utf-8")
        raw = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in configuration file '{p}': {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Could not read configuration file '{p}': {exc}") from exc

    validate_config_dict(raw)
    return MLPConfig.from_dict(raw)


def version_callback(value: bool) -> None:
    if value:
        typer.echo(f"fpgatrain {__version__}")
        raise typer.Exit()


@app.callback()
def root(
    version: Annotated[
        bool | None,
        typer.Option(
            "--version",
            "-v",
            help="Show the version and exit.",
            callback=version_callback,
            is_eager=True,
        ),
    ] = None,
) -> None:
    """FPGATrain command-line interface."""


@app.command(name="version")
def version_cmd() -> None:
    """Print the installed fpgatrain version."""
    typer.echo(f"fpgatrain {__version__}")


@app.command(name="train")
def train_cmd(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to JSON configuration file."),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Path to output JSON results file."),
    ],
    steps: Annotated[
        int,
        typer.Option("--steps", "-s", help="Number of training steps to execute."),
    ] = 1,
    backend: Annotated[
        str,
        typer.Option("--backend", "-b", help="Execution backend ('reference' or 'simulation')."),
    ] = "reference",
) -> None:
    """Train a fixed-point MLP model using the specified JSON configuration."""
    try:
        cfg = _load_and_validate_config(config)
        res = train_mlp(config=cfg, steps=steps, backend=backend)
        output.parent.mkdir(parents=True, exist_ok=True)
        res.to_json(output)
        typer.echo(
            f"Training complete: steps={res.steps_run} final_loss={res.final_loss:.6f} "
            f"sat_count={res.sat_count} zero_upd_rate={res.zero_update_rate:.4f} -> {output}"
        )
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command(name="evaluate")
def evaluate_cmd(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to JSON configuration file."),
    ],
    input_file: Annotated[
        Path,
        typer.Option("--input", "-i", help="Path to input JSON file containing samples."),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Path to output predictions JSON file."),
    ],
) -> None:
    """Evaluate an MLP model on input vectors from a JSON file."""
    try:
        cfg = _load_and_validate_config(config)
        if not input_file.exists():
            raise FileNotFoundError(f"Input file not found: {input_file}")
        try:
            input_data = json.loads(input_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in input file '{input_file}': {exc}") from exc

        inputs: list[list[int]] | None = None
        targets: list[list[int]] | None = None
        weights: dict[str, Any] | None = None

        if isinstance(input_data, list):
            inputs = input_data
        elif isinstance(input_data, dict):
            inputs = input_data.get("inputs")
            targets = input_data.get("targets")
            weights = input_data.get("weights")
        else:
            raise ValueError(
                f"Expected list or dictionary in input file, got {type(input_data).__name__}"
            )

        res = evaluate_mlp(config=cfg, weights=weights, inputs=inputs, targets=targets)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(res, indent=2), encoding="utf-8")
        typer.echo(f"Evaluation complete: evaluated {res['sample_count']} samples -> {output}")
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command(name="generate-rtl")
def generate_rtl_cmd(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to JSON configuration file."),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Path to destination directory for RTL package."),
    ],
) -> None:
    """Generate and package RTL sources matching the specified configuration."""
    try:
        cfg = _load_and_validate_config(config)
        res = generate_rtl(config=cfg, output_dir=output)
        typer.echo(
            f"RTL package generated in {output} (files={len(res['files'])}, "
            f"manifest={res['manifest_path']})"
        )
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command(name="simulate")
def simulate_cmd(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to JSON configuration file."),
    ],
    top: Annotated[
        str,
        typer.Option("--top", "-t", help="Top-level Verilog module name."),
    ] = "ft_mlp_trainer",
    vec_count: Annotated[
        int,
        typer.Option("--vec-count", help="Number of test vectors / passes to simulate."),
    ] = 1,
) -> None:
    """Run Verilator cocotb simulation for the specified RTL module."""
    try:
        cfg = _load_and_validate_config(config)
        res = run_simulation(config=cfg, top=top, vec_count=vec_count)
        typer.echo(
            f"Simulation {res['status']}: top={top} vec_count={vec_count} sim={res['sim']}"
        )
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command(name="benchmark")
def benchmark_cmd(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to JSON configuration file."),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Path to output JSON benchmark file."),
    ],
    steps: Annotated[
        int,
        typer.Option("--steps", "-s", help="Number of benchmark training steps."),
    ] = 20,
    mode: Annotated[
        str,
        typer.Option("--mode", "-m", help="Benchmark mode: auto, verilator, or reference."),
    ] = "auto",
    replay_en: Annotated[
        bool,
        typer.Option("--replay-en/--no-replay-en", help="Enable continual-learning replay write."),
    ] = False,
) -> None:
    """Run performance benchmark across training passes and write metrics to JSON."""
    try:
        cfg = _load_and_validate_config(config)
        bench_res = run_benchmark_case(
            cfg,
            passes_ref=steps,
            passes_sim=steps,
            replay_en=replay_en,
            mode=mode,
        )
        t0 = time.perf_counter()
        res = train_mlp(config=cfg, steps=steps, backend="reference")
        elapsed = bench_res.timing["python_ref_runtime_s"] or (time.perf_counter() - t0)

        samples_total = steps * cfg.batch_size
        samples_per_sec = samples_total / elapsed if elapsed > 0 else 0.0
        ms_per_step = (elapsed * 1000.0) / steps if steps > 0 else 0.0

        bench_dict = bench_res.to_dict(include_timing=True)
        bench_data = {
            "config": cfg.to_dict(),
            "steps_run": steps,
            "samples_total": samples_total,
            "total_time_s": elapsed,
            "samples_per_sec": samples_per_sec,
            "latency_ms_per_step": ms_per_step,
            "final_loss": res.final_loss,
            "sat_count": res.sat_count,
            "zero_update_rate": res.zero_update_rate,
            "bit_exact": (
                bench_res.simulation["bit_exact_match"]
                if bench_res.simulation["bit_exact_match"] is not None
                else True
            ),
            "memory_footprint": bench_dict["memory_footprint"],
            "simulation": bench_dict["simulation"],
            "timing": bench_dict["timing"],
            "runtime_policy": bench_dict["runtime_policy"],
            "total_params": bench_dict["total_params"],
            "param_updates_per_pass": bench_dict["param_updates_per_pass"],
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(bench_data, indent=2), encoding="utf-8")
        cyc_str = (
            f", cycles/pass={bench_res.simulation['cycles_per_pass']}"
            if bench_res.simulation["cycles_per_pass"] is not None
            else ""
        )
        typer.echo(
            f"Benchmark complete: {samples_per_sec:.2f} samples/sec "
            f"({ms_per_step:.2f} ms/step, total {elapsed:.4f}s{cyc_str}) -> {output}"
        )
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


def main() -> None:
    """Console script entry point."""
    app()


if __name__ == "__main__":
    main()
