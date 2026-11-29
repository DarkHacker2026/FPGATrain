# SPDX-License-Identifier: Apache-2.0
"""Run fixed-point MNIST MLP simulation from YAML config."""

from __future__ import annotations

from pathlib import Path

from fpgatrain import MLP, load_config, train


def main() -> None:
    cfg = load_config(Path(__file__).with_name("mnist_mlp.yaml"))
    model = MLP(
        cfg.layers,
        activation=cfg.activation,
        loss=cfg.loss,
        optimizer=cfg.optimizer,
        config=cfg.fixed_point,
        init_seed=cfg.seed,
    )
    res = train(
        model,
        dataset=cfg.dataset,
        backend="simulation",
        steps=cfg.steps,
        batch_size=cfg.batch_size,
        learning_rate=2.0**cfg.lr_shift,
        momentum_shift=cfg.momentum_shift,
        grad_clip=cfg.grad_clip,
        seed=cfg.seed,
    )
    print(f"Provenance: {res.provenance}")
    print(f"Test accuracy: {res.final_accuracy:.4f}")
    print(f"Saturation count: {res.sat_count}")


if __name__ == "__main__":
    main()
