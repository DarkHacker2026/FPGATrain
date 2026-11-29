# SPDX-License-Identifier: Apache-2.0
"""Pre-registered validation-only Phase 1c confirmation script."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from fpgatrain.api import (
    evaluate_model,
    load_mnist_splits,
    quantize_uint8_dataset,
    simulate_training,
)
from fpgatrain.model.layers import MLP
from fpgatrain.quant.fixed_point import FixedPointConfig

FLOAT32_SGD_MSE_BASELINE = 0.9506
REQUIRED_ACC = FLOAT32_SGD_MSE_BASELINE - 0.01  # 0.9406


def make_cfg() -> FixedPointConfig:
    return FixedPointConfig(
        act_width=16,
        act_frac=10,
        weight_width=16,
        weight_frac=10,
        grad_width=18,
        grad_frac=12,
        accum_width=38,
        accum_frac=20,
        optimizer_state_width=22,
        optimizer_state_frac=14,
        rounding="stochastic",
        saturation=True,
        stochastic_seed=0xA5A5,
        stochastic_lfsr_width=16,
    )


def _eval_val_trajectory(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Train once up to 10 epochs and record ONLY validation accuracy at epochs 6, 8, 10."""
    cfg = make_cfg()
    (x_tr, y_tr), (x_va, y_va), _, _ = load_mnist_splits(
        train_samples=10000,
        val_samples=2000,
        test_samples=10000,
        seed=spec["seed"],
    )
    q_tr = quantize_uint8_dataset(x_tr, cfg)
    q_va = quantize_uint8_dataset(x_va, cfg)
    y_tr_l = [int(v) for v in y_tr]
    y_va_l = [int(v) for v in y_va]

    model = MLP(
        [784, 64, 10],
        loss="mse",
        optimizer="sgd_momentum",
        config=cfg,
        init_seed=spec["seed"],
    )
    milestones = (6, 8, 10)
    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    def _on_ep(ep: int, mdl: MLP, sat_tot: int, zero_u: int, tot_u: int) -> None:
        if ep not in milestones:
            return
        val_acc = evaluate_model(mdl, q_va, y_va_l)
        records.append(
            {
                "id": f"val_lr{spec['lr_shift']}_ts{spec['target_shift']}_ep{ep}",
                "lr_shift": spec["lr_shift"],
                "target_shift": spec["target_shift"],
                "momentum_shift": 1,
                "epochs": ep,
                "val_accuracy": val_acc,
                "sat_count": sat_tot,
                "zero_update_rate": (zero_u / tot_u) if tot_u > 0 else 0.0,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
        )

    simulate_training(
        model,
        q_tr,
        y_tr_l,
        epochs=10,
        batch_size=16,
        lr_shift=spec["lr_shift"],
        momentum_shift=1,
        grad_clip=None,
        seed=spec["seed"],
        target_shift=spec["target_shift"],
        on_epoch_end=_on_ep,
    )
    return records


def _final_test_once(winner: dict[str, Any], seed: int) -> dict[str, Any]:
    """Train the frozen validation-selected configuration once and evaluate test once."""
    cfg = make_cfg()
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te), checksums = load_mnist_splits(
        train_samples=10000,
        val_samples=2000,
        test_samples=10000,
        seed=seed,
    )
    q_tr = quantize_uint8_dataset(x_tr, cfg)
    q_va = quantize_uint8_dataset(x_va, cfg)
    q_te = quantize_uint8_dataset(x_te, cfg)
    model = MLP(
        [784, 64, 10],
        loss="mse",
        optimizer="sgd_momentum",
        config=cfg,
        init_seed=seed,
    )
    t0 = time.perf_counter()
    res = simulate_training(
        model,
        q_tr,
        [int(v) for v in y_tr],
        val_inputs=q_va,
        val_labels=[int(v) for v in y_va],
        test_inputs=q_te,
        test_labels=[int(v) for v in y_te],
        epochs=winner["epochs"],
        batch_size=16,
        lr_shift=winner["lr_shift"],
        momentum_shift=1,
        grad_clip=None,
        seed=seed,
        target_shift=winner["target_shift"],
    )
    return {
        "lr_shift": winner["lr_shift"],
        "target_shift": winner["target_shift"],
        "momentum_shift": 1,
        "epochs": winner["epochs"],
        "val_accuracy": res.val_accuracy,
        "test_accuracy": res.final_accuracy,
        "gap_to_baseline_pp": (FLOAT32_SGD_MSE_BASELINE - res.final_accuracy) * 100.0,
        "sat_count": res.sat_count,
        "zero_update_rate": res.zero_update_rate,
        "steps_run": res.steps_run,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checksums": checksums,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-registered validation-only Phase 1c gate.")
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/artifacts/phase1c/phase1c_confirmation.json"),
    )
    args = parser.parse_args(argv)

    specs = [
        {"lr_shift": lrs, "target_shift": ts, "seed": args.seed}
        for lrs in (-8, -7)
        for ts in (0, 1)
    ]
    val_records: list[dict[str, Any]] = []
    if args.workers <= 1:
        for s in specs:
            val_records.extend(_eval_val_trajectory(s))
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(specs))) as pool:
            for recs in pool.map(_eval_val_trajectory, specs):
                val_records.extend(recs)

    for r in val_records:
        print(
            f"[VAL] {r['id']} | val={r['val_accuracy']*100:.2f}% "
            f"sat={r['sat_count']} zero_upd={r['zero_update_rate']*100:.2f}% ({r['elapsed_s']}s)",
            flush=True,
        )

    winner = max(val_records, key=lambda r: r["val_accuracy"])
    print(
        f"\n[SELECTED BY VAL ONLY] {winner['id']} (val={winner['val_accuracy']*100:.2f}%)",
        flush=True,
    )

    final = _final_test_once(winner, args.seed)
    status = "TARGET MET" if final["test_accuracy"] >= REQUIRED_ACC else "TARGET NOT MET"
    print(
        f"[FINAL SINGLE TEST] status={status} test={final['test_accuracy']*100:.2f}% "
        f"gap={final['gap_to_baseline_pp']:+.2f} pp sat={final['sat_count']}",
        flush=True,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "status": status,
                "required_accuracy": REQUIRED_ACC,
                "float32_sgd_mse_baseline": FLOAT32_SGD_MSE_BASELINE,
                "validation_grid": val_records,
                "selected_by_validation": winner,
                "final_single_test_evaluation": final,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
