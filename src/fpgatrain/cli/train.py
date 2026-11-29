# SPDX-License-Identifier: Apache-2.0
"""CLI ``train`` subcommand implementation."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from fpgatrain.api import train as api_train
from fpgatrain.config import load_config
from fpgatrain.model.layers import MLP


def run_train_command(
    config: Annotated[
        Path, typer.Option("--config", exists=True, help="Path to YAML config file.")
    ],
    backend: Annotated[str, typer.Option("--backend", help="Execution backend.")] = "simulation",
    steps: Annotated[
        int | None, typer.Option("--steps", help="Override number of training steps.")
    ] = None,
    train_samples: Annotated[
        int, typer.Option("--train-samples", help="MNIST train sample count.")
    ] = 10000,
    val_samples: Annotated[
        int, typer.Option("--val-samples", help="MNIST validation sample count.")
    ] = 2000,
    test_samples: Annotated[
        int, typer.Option("--test-samples", help="MNIST test sample count.")
    ] = 10000,
) -> None:
    """Train a fixed-point MLP using the specified YAML configuration."""
    cfg = load_config(config)
    model = MLP(
        cfg.layers,
        activation=cfg.activation,
        loss=cfg.loss,
        optimizer=cfg.optimizer,
        config=cfg.fixed_point,
        init_seed=cfg.seed,
    )
    n_steps = steps if steps is not None else cfg.steps
    res = api_train(
        model,
        dataset=cfg.dataset,
        backend=backend,
        steps=n_steps,
        batch_size=cfg.batch_size,
        learning_rate=2.0**cfg.lr_shift,
        momentum_shift=cfg.momentum_shift,
        grad_clip=cfg.grad_clip,
        train_samples=train_samples,
        val_samples=val_samples,
        test_samples=test_samples,
        seed=cfg.seed,
    )
    typer.echo(
        f"provenance={res.provenance} steps={res.steps_run} "
        f"val_acc={res.val_accuracy} test_acc={res.final_accuracy:.4f} "
        f"sat={res.sat_count} zero_upd_rate={res.zero_update_rate:.4f}"
    )
