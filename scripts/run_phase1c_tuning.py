# SPDX-License-Identifier: Apache-2.0
"""Phase 1c: Diagnostic & tuning campaign to close the fixed-point MNIST accuracy gap."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from fpgatrain.api import (
    evaluate_model,
    load_mnist_splits,
    quantize_uint8_dataset,
    simulate_training,
    train_step,
)
from fpgatrain.model.layers import MLP
from fpgatrain.model.losses import MSELoss
from fpgatrain.model.optimizers import SGD
from fpgatrain.quant.fixed_point import FixedPointConfig
from fpgatrain.quant.stochastic import RngStreams

plt.switch_backend("Agg")

FLOAT32_SGD_MSE_BASELINE = 0.9506
REQUIRED_ACC = FLOAT32_SGD_MSE_BASELINE - 0.01  # 0.9406


def make_w16_cfg(
    *,
    grad_width: int = 18,
    grad_frac: int = 12,
    accum_width: int = 38,
    accum_frac: int = 20,
    opt_width: int = 22,
    opt_frac: int = 14,
    rounding: str = "stochastic",
    saturation: bool = True,
) -> FixedPointConfig:
    return FixedPointConfig(
        act_width=16,
        act_frac=10,
        weight_width=16,
        weight_frac=10,
        grad_width=grad_width,
        grad_frac=grad_frac,
        accum_width=accum_width,
        accum_frac=accum_frac,
        optimizer_state_width=opt_width,
        optimizer_state_frac=opt_frac,
        rounding=rounding,  # type: ignore[arg-type]
        saturation=saturation,
        stochastic_seed=0xA5A5,
        stochastic_lfsr_width=16,
    )


def run_gradient_diagnostics(
    x_tr: np.ndarray,
    y_tr: list[int],
    *,
    seed: int = 20261128,
    sample_count: int = 256,
) -> dict[str, Any]:
    """Measure exact gradient, effective-step, and below-LSB statistics."""
    cfg = make_w16_cfg()
    q_tr = quantize_uint8_dataset(x_tr[:sample_count], cfg)
    y_sub = y_tr[:sample_count]

    out_stats: dict[str, Any] = {
        "weight_width": cfg.weight_width,
        "weight_frac": cfg.weight_frac,
        "weight_lsb_real": 2.0 ** (-cfg.weight_frac),
        "grad_width": cfg.grad_width,
        "grad_frac": cfg.grad_frac,
        "grad_lsb_real": 2.0 ** (-cfg.grad_frac),
    }

    for mom_label, mom_shift in (("no_momentum", None), ("momentum_shift_3", 3)):
        model = MLP(
            [784, 64, 10],
            loss="mse",
            optimizer="sgd_momentum" if mom_shift is not None else "sgd",
            config=cfg,
            init_seed=seed,
        )
        opt = SGD(lr_shift=-7, momentum_shift=mom_shift, grad_clip=None)
        streams = RngStreams(cfg.stochastic_seed, cfg.stochastic_lfsr_width)
        loss_fn = MSELoss(cfg)

        raw_gw_mags: list[int] = []
        quant_gw_mags: list[int] = []
        zero_grads = 0
        total_grads = 0
        below_w_lsb = 0
        zero_updates = 0
        sat_total = 0

        for start in range(0, sample_count, 16):
            bx = q_tr[start : start + 16]
            by = y_sub[start : start + 16]
            # Capture raw integer gradients from sample 0 of first few batches
            if start < 64:
                for x, lbl in zip(bx[:4], by[:4], strict=True):
                    preds, cache, _ = model.forward_with_cache(x, rng_streams=streams)
                    g_out, _ = loss_fn.grad(preds, lbl, prng=streams.get("loss"))
                    for idx in range(1, -1, -1):
                        layer_in, pre_act = cache[idx]
                        if idx == 0:
                            assert pre_act is not None
                            g_out = model.activation.backward(g_out, pre_act)
                        g_in, gw, _, _ = model.linear_layers[idx].backward(
                            g_out,
                            layer_in,
                            compute_grad_in=(idx > 0),
                            prng=streams.get(f"backward_layer_{idx}"),
                        )
                        for row, a_row_idx in zip(gw, range(len(gw)), strict=True):
                            _ = a_row_idx
                            for gval in row:
                                total_grads += 1
                                ag = abs(gval)
                                quant_gw_mags.append(ag)
                                if ag == 0:
                                    zero_grads += 1
                                # Effective step = |gval| * 2^-7 in real units
                                eff_step = (ag / float(1 << cfg.grad_frac)) * (2.0**-7)
                                if eff_step < (2.0 ** (-cfg.weight_frac)):
                                    below_w_lsb += 1
                        # Also sample raw unshifted |g_out[i] * layer_in[j]| for layer 1
                        if idx == 1:
                            for go in g_out:
                                for li in layer_in:
                                    raw_gw_mags.append(abs(go * li))
                        if idx > 0:
                            assert g_in is not None
                            g_out = g_in

            m = train_step(model, bx, by, optimizer=opt, rng_streams=streams)
            zero_updates += m.zero_updates
            sat_total += m.sat_count

        nz = sorted(v for v in quant_gw_mags if v > 0)
        nz_raw = sorted(v for v in raw_gw_mags if v > 0)
        out_stats[mom_label] = {
            "zero_grad_frac": zero_grads / max(total_grads, 1),
            "below_weight_lsb_frac": below_w_lsb / max(total_grads, 1),
            "step_zero_update_rate": zero_updates / max((sample_count // 16) * 50890, 1),
            "sat_count": sat_total,
            "nonzero_quant_grad_count": len(nz),
            "nonzero_quant_grad_quantiles_int": {
                "min": nz[0] if nz else 0,
                "p25": nz[len(nz) // 4] if nz else 0,
                "p50": nz[len(nz) // 2] if nz else 0,
                "p75": nz[(3 * len(nz)) // 4] if nz else 0,
                "p95": nz[int(0.95 * len(nz))] if nz else 0,
                "max": nz[-1] if nz else 0,
            },
            "nonzero_raw_prod_quantiles_int": {
                "p50": nz_raw[len(nz_raw) // 2] if nz_raw else 0,
                "p95": nz_raw[int(0.95 * len(nz_raw))] if nz_raw else 0,
                "max": nz_raw[-1] if nz_raw else 0,
            },
        }
    return out_stats


def _run_single_experiment(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Run one experiment (or milestone trajectory) and return result record(s)."""
    exp_id = spec["exp_id"]
    cfg = FixedPointConfig(**spec["config"])
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te), _ = load_mnist_splits(
        train_samples=spec["train_samples"],
        val_samples=spec["val_samples"],
        test_samples=spec["test_samples"],
        seed=spec["seed"],
    )
    q_tr = quantize_uint8_dataset(x_tr, cfg)
    q_va = quantize_uint8_dataset(x_va, cfg)
    q_te = quantize_uint8_dataset(x_te, cfg)
    y_tr_l = [int(v) for v in y_tr]
    y_va_l = [int(v) for v in y_va]
    y_te_l = [int(v) for v in y_te]

    model = MLP(
        [784, 64, 10],
        loss="mse",
        optimizer="sgd_momentum" if spec["momentum_shift"] is not None else "sgd",
        config=cfg,
        init_seed=spec["seed"],
    )

    milestones: tuple[int, ...] = tuple(spec.get("eval_epochs", (spec["epochs"],)))
    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    def _on_epoch(
        ep: int, mdl: MLP, sat_tot: int, zero_u: int, tot_u: int
    ) -> None:
        if ep not in milestones:
            return
        val_acc = evaluate_model(mdl, q_va, y_va_l)
        test_acc = evaluate_model(mdl, q_te, y_te_l)
        rec = {
            "id": f"{exp_id}_ep{ep}" if len(milestones) > 1 else exp_id,
            "experiment": spec["experiment"],
            "name": f"{spec['name']}_ep{ep}" if len(milestones) > 1 else spec["name"],
            "epochs": ep,
            "batch_size": spec["batch_size"],
            "lr_shift": spec["lr_shift"],
            "momentum_shift": spec["momentum_shift"],
            "grad_clip": spec["grad_clip"],
            "target_shift": spec["target_shift"],
            "config": spec["config"],
            "val_accuracy": val_acc,
            "test_accuracy": test_acc,
            "gap_to_baseline_pp": (FLOAT32_SGD_MSE_BASELINE - test_acc) * 100.0,
            "sat_count": sat_tot,
            "zero_update_rate": (zero_u / tot_u) if tot_u > 0 else 0.0,
            "diverged": test_acc < 0.25,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        records.append(rec)

    simulate_training(
        model,
        q_tr,
        y_tr_l,
        epochs=spec["epochs"],
        batch_size=spec["batch_size"],
        lr_shift=spec["lr_shift"],
        momentum_shift=spec["momentum_shift"],
        grad_clip=spec["grad_clip"],
        seed=spec["seed"],
        target_shift=spec["target_shift"],
        on_epoch_end=_on_epoch,
    )
    return records


def load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        done[rec["id"]] = rec
    return done


def append_checkpoint(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def run_specs(
    specs: list[dict[str, Any]],
    ckpt_path: Path,
    *,
    workers: int = 4,
) -> list[dict[str, Any]]:
    done = load_checkpoint(ckpt_path)
    pending: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []

    for s in specs:
        milestones = tuple(s.get("eval_epochs", (s["epochs"],)))
        expected_ids = [
            f"{s['exp_id']}_ep{ep}" if len(milestones) > 1 else s["exp_id"]
            for ep in milestones
        ]
        if all(eid in done for eid in expected_ids):
            for eid in expected_ids:
                results.append(done[eid])
            print(f"[RESUME] Skipped already-checkpointed {s['exp_id']}", flush=True)
        else:
            pending.append(s)

    if pending:
        if workers <= 1 or len(pending) <= 1:
            for s in pending:
                recs = _run_single_experiment(s)
                append_checkpoint(ckpt_path, recs)
                for r in recs:
                    print(
                        f"[DONE] {r['id']} | test={r['test_accuracy']*100:.2f}% "
                        f"val={r['val_accuracy']*100:.2f}% "
                        f"zero_upd={r['zero_update_rate']*100:.1f}% "
                        f"sat={r['sat_count']} ({r['elapsed_s']}s)",
                        flush=True,
                    )
                    results.append(r)
        else:
            with ProcessPoolExecutor(max_workers=min(workers, len(pending))) as pool:
                futures = [pool.submit(_run_single_experiment, s) for s in pending]
                for fut in futures:
                    recs = fut.result()
                    append_checkpoint(ckpt_path, recs)
                    for r in recs:
                        print(
                            f"[DONE] {r['id']} | test={r['test_accuracy']*100:.2f}% "
                            f"val={r['val_accuracy']*100:.2f}% "
                            f"zero_upd={r['zero_update_rate']*100:.1f}% "
                            f"sat={r['sat_count']} ({r['elapsed_s']}s)",
                            flush=True,
                        )
                        results.append(r)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 1c fixed-point accuracy tuning.")
    parser.add_argument("--train-samples", type=int, default=10000)
    parser.add_argument("--validation-samples", type=int, default=2000)
    parser.add_argument("--test-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("docs/artifacts/phase1c"))
    parser.add_argument("--report", type=Path, default=Path("docs/phase1c_results.md"))
    args = parser.parse_args(argv)

    ckpt_path = args.output_dir / "phase1c_checkpoint.jsonl"
    (x_tr, y_tr), _, _, checksums = load_mnist_splits(
        train_samples=args.train_samples,
        val_samples=args.validation_samples,
        test_samples=args.test_samples,
        seed=args.seed,
    )
    y_tr_l = [int(v) for v in y_tr]

    print("Running gradient & zero-update diagnostics...", flush=True)
    diag = run_gradient_diagnostics(x_tr, y_tr_l, seed=args.seed)
    print(json.dumps(diag, indent=2), flush=True)

    base_cfg = make_w16_cfg().__dict__
    all_results: list[dict[str, Any]] = []

    def _spec(
        exp_id: str,
        experiment: str,
        name: str,
        *,
        epochs: int = 10,
        lr_shift: int = -7,
        momentum_shift: int | None = 3,
        grad_clip: int | None = None,
        target_shift: int = 0,
        cfg_dict: dict[str, Any] | None = None,
        eval_epochs: tuple[int, ...] | None = None,
    ) -> dict[str, Any]:
        s: dict[str, Any] = {
            "exp_id": exp_id,
            "experiment": experiment,
            "name": name,
            "epochs": epochs,
            "batch_size": args.batch_size,
            "lr_shift": lr_shift,
            "momentum_shift": momentum_shift,
            "grad_clip": grad_clip,
            "target_shift": target_shift,
            "config": cfg_dict if cfg_dict is not None else dict(base_cfg),
            "train_samples": args.train_samples,
            "val_samples": args.validation_samples,
            "test_samples": args.test_samples,
            "seed": args.seed,
        }
        if eval_epochs is not None:
            s["eval_epochs"] = eval_epochs
        return s

    # Experiment 1: Longer training (10, 20, 30 epochs on single trajectory)
    exp1 = run_specs(
        [
            _spec(
                "exp1_long",
                "1_longer_training",
                "w16_p1_mom3_lr-7",
                epochs=30,
                eval_epochs=(10, 20, 30),
            )
        ],
        ckpt_path,
        workers=1,
    )
    all_results.extend(exp1)

    # Experiment 2: LR sweep (-10 .. -4) at 10 epochs
    exp2_specs = [
        _spec(
            f"exp2_lr_{lrs}",
            "2_lr_sweep",
            f"w16_p1_mom3_lr{lrs}",
            epochs=10,
            lr_shift=lrs,
        )
        for lrs in (-10, -9, -8, -7, -6, -5, -4)
    ]
    exp2 = run_specs(exp2_specs, ckpt_path, workers=args.workers)
    all_results.extend(exp2)
    best_lr = max(
        (r for r in exp2 if not r["diverged"]),
        key=lambda r: r["val_accuracy"],
    )["lr_shift"]

    # Experiment 3: Gradient-scale diagnosis (grad_frac 12, 14, 16)
    exp3_specs = [
        _spec(
            f"exp3_gfrac_{gf}",
            "3_grad_scale",
            f"w16_gfrac{gf}_lr{best_lr}",
            epochs=10,
            lr_shift=best_lr,
            cfg_dict=make_w16_cfg(grad_width=18 + (gf - 12), grad_frac=gf).__dict__,
        )
        for gf in (12, 14, 16)
    ]
    exp3 = run_specs(exp3_specs, ckpt_path, workers=args.workers)
    all_results.extend(exp3)

    # Experiment 4: Momentum ablation (off, 1, 2, 3, 4)
    exp4_specs = [
        _spec(
            f"exp4_mom_{ms}",
            "4_momentum_ablation",
            f"w16_mom{ms}_lr{best_lr}",
            epochs=10,
            lr_shift=best_lr,
            momentum_shift=ms,
        )
        for ms in (None, 1, 2, 3, 4)
    ]
    exp4 = run_specs(exp4_specs, ckpt_path, workers=args.workers)
    all_results.extend(exp4)

    # Experiment 5: Weight/gradient precision split (w=16, grad_width in 12,14,16,18,20)
    exp5_specs = [
        _spec(
            f"exp5_gw_{gw}",
            "5_precision_split",
            f"w16_gw{gw}_lr{best_lr}",
            epochs=10,
            lr_shift=best_lr,
            cfg_dict=make_w16_cfg(
                grad_width=gw,
                grad_frac=max(8, gw - 6),
                accum_width=max(38, gw + 20),
            ).__dict__,
        )
        for gw in (12, 14, 16, 18, 20)
    ]
    exp5 = run_specs(exp5_specs, ckpt_path, workers=args.workers)
    all_results.extend(exp5)

    # Experiment 6: MSE target-scale ablation (0.5, 1.0, 2.0)
    exp6_specs = [
        _spec(
            f"exp6_tshift_{ts}",
            "6_mse_target_scale",
            f"w16_tshift{ts}_lr{best_lr}",
            epochs=10,
            lr_shift=best_lr,
            target_shift=ts,
        )
        for ts in (-1, 0, 1)
    ]
    exp6 = run_specs(exp6_specs, ckpt_path, workers=args.workers)
    all_results.extend(exp6)

    best = max(all_results, key=lambda r: r["val_accuracy"])
    met = best["test_accuracy"] >= REQUIRED_ACC
    status = "TARGET MET" if met else "TARGET NOT MET"

    # Save CSV, JSON, plot, and Markdown report
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "phase1c_results.csv"
    json_path = args.output_dir / "phase1c_results.json"
    plot_path = args.output_dir / "phase1c_summary.png"

    fieldnames = [
        "id",
        "experiment",
        "name",
        "epochs",
        "batch_size",
        "lr_shift",
        "momentum_shift",
        "grad_clip",
        "target_shift",
        "val_accuracy",
        "test_accuracy",
        "gap_to_baseline_pp",
        "sat_count",
        "zero_update_rate",
        "diverged",
        "elapsed_s",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in all_results:
            w.writerow({k: r[k] for k in fieldnames})

    json_path.write_text(
        json.dumps(
            {
                "status": status,
                "required_accuracy": REQUIRED_ACC,
                "float32_sgd_mom_mse_baseline": FLOAT32_SGD_MSE_BASELINE,
                "best": best,
                "diagnostics": diag,
                "dataset_checksums": checksums,
                "results": all_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))
    lr_pts = sorted(exp2, key=lambda r: r["lr_shift"])
    ax.plot(
        [r["lr_shift"] for r in lr_pts],
        [r["test_accuracy"] * 100.0 for r in lr_pts],
        marker="o",
        label="Exp 2: LR Shift Sweep (10 ep)",
    )
    ax.axhline(
        FLOAT32_SGD_MSE_BASELINE * 100.0,
        linestyle="--",
        color="tab:orange",
        label="Float32 SGD+mom MSE (95.06%)",
    )
    ax.axhline(
        REQUIRED_ACC * 100.0,
        linestyle=":",
        color="tab:green",
        label="Acceptance Gate (94.06%)",
    )
    ax.set_xlabel("lr_shift (learning rate = 2^lr_shift)")
    ax.set_ylabel("MNIST Test Accuracy (%)")
    ax.set_title("Phase 1c: Fixed-Point LR Sweep vs. Acceptance Gate")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    lines = [
        "# FPGATrain Phase 1c Tuning Results",
        "",
        f"**Acceptance Status:** `{status}`",
        f"- **Float32 SGD+momentum MSE (10k):** `{FLOAT32_SGD_MSE_BASELINE*100:.2f}%`",
        f"- **Required fixed-point accuracy (<= 1.00 pp gap):** `{REQUIRED_ACC*100:.2f}%`",
        f"- **Best fixed-point result:** `{best['name']}` (`{best['test_accuracy']*100:.2f}%`, "
        f"gap `{best['gap_to_baseline_pp']:+.2f} pp`)",
        "",
        "## Diagnostics (Zero-Update & Gradient Distribution)",
        "",
        "```json",
        json.dumps(diag, indent=2),
        "```",
        "",
        "## All Phase 1c Experiments",
        "",
        "| Experiment | Name | Epochs | LR Shift | Mom Shift | Target Shift | "
        "Val Acc | Test Acc | Gap (pp) | Sat | Zero-Upd | Diverged |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in all_results:
        lines.append(
            f"| `{r['experiment']}` | `{r['name']}` | {r['epochs']} | `{r['lr_shift']}` | "
            f"`{r['momentum_shift']}` | `{r['target_shift']}` | "
            f"{r['val_accuracy']*100:.2f}% | {r['test_accuracy']*100:.2f}% | "
            f"{r['gap_to_baseline_pp']:+.2f} | {r['sat_count']} | "
            f"{r['zero_update_rate']*100:.2f}% | `{r['diverged']}` |"
        )
    lines.extend(["", "![Phase 1c LR Sweep](artifacts/phase1c/phase1c_summary.png)", ""])
    args.report.write_text("\n".join(lines), encoding="utf-8")

    print(f"PHASE 1C STATUS: {status} (best={best['test_accuracy']*100:.2f}%)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
