# SPDX-License-Identifier: Apache-2.0
"""Run Phase 1 representative MNIST Float32 baselines and staged fixed-point sweep."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from fpgatrain.api import PrecisionSearch, SweepCandidate, load_mnist_splits

plt.switch_backend("Agg")


def run_float32_baseline(
    *,
    name: str,
    loss_kind: str,
    opt_kind: str,
    lr: float,
    momentum: float,
    weight_decay: float,
    dropout: float,
    epochs: int,
    batch_size: int,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    """Train a Float32 PyTorch 784-64-10 MLP baseline and evaluate on val & test sets."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    layers: list[nn.Module] = []
    if dropout > 0.0:
        layers.append(nn.Dropout(dropout))
    layers.extend([nn.Linear(784, 64), nn.ReLU()])
    if dropout > 0.0:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(64, 10))
    net = nn.Sequential(*layers).to(device)

    xtr_t = torch.from_numpy(x_tr.astype(np.float32) / 255.0).to(device)
    ytr_t = torch.from_numpy(y_tr.astype(np.int64)).to(device)
    xva_t = torch.from_numpy(x_va.astype(np.float32) / 255.0).to(device)
    yva_t = torch.from_numpy(y_va.astype(np.int64)).to(device)
    xte_t = torch.from_numpy(x_te.astype(np.float32) / 255.0).to(device)
    yte_t = torch.from_numpy(y_te.astype(np.int64)).to(device)

    ytr_oh = torch.zeros(len(y_tr), 10, dtype=torch.float32, device=device)
    ytr_oh[torch.arange(len(y_tr), device=device), ytr_t] = 1.0

    opt: torch.optim.Optimizer
    if opt_kind == "sgd":
        opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    elif opt_kind == "adamw":
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    gen = torch.Generator(device=device).manual_seed(seed)

    t0 = time.perf_counter()
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(xtr_t), generator=gen, device=device)
        for start in range(0, len(xtr_t), batch_size):
            idx = perm[start : start + batch_size]
            out = net(xtr_t[idx])
            if loss_kind == "mse":
                loss = 0.5 * ((out - ytr_oh[idx]) ** 2).sum() / float(len(idx))
            else:
                loss = nn.functional.cross_entropy(out, ytr_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    elapsed_s = time.perf_counter() - t0

    net.eval()
    with torch.no_grad():
        val_acc = float((net(xva_t).argmax(1) == yva_t).float().mean().item())
        test_acc = float((net(xte_t).argmax(1) == yte_t).float().mean().item())

    prov = (
        "GPU MEASUREMENT (PyTorch Float32)"
        if device.type == "cuda"
        else "CPU MEASUREMENT (PyTorch Float32)"
    )
    return {
        "name": name,
        "loss": loss_kind,
        "optimizer": opt_kind,
        "lr": lr,
        "momentum": momentum,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "epochs": epochs,
        "batch_size": batch_size,
        "train_samples": int(len(x_tr)),
        "val_samples": int(len(x_va)),
        "test_samples": int(len(x_te)),
        "val_accuracy": val_acc,
        "test_accuracy": test_acc,
        "elapsed_s": round(elapsed_s, 3),
        "provenance": prov,
    }


def write_csv(path: Path, candidates: list[SweepCandidate]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "stage",
        "name",
        "act_width",
        "act_frac",
        "weight_width",
        "weight_frac",
        "grad_width",
        "grad_frac",
        "accum_width",
        "accum_frac",
        "optimizer_state_width",
        "optimizer_state_frac",
        "rounding",
        "saturation",
        "lr_shift",
        "grad_clip",
        "momentum_shift",
        "train_samples",
        "val_samples",
        "test_samples",
        "val_accuracy",
        "test_accuracy",
        "sat_count",
        "zero_update_rate",
        "rationale",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for c in candidates:
            cfg = c.config
            writer.writerow(
                {
                    "stage": c.stage,
                    "name": c.name,
                    "act_width": cfg.act_width,
                    "act_frac": cfg.act_frac,
                    "weight_width": cfg.weight_width,
                    "weight_frac": cfg.weight_frac,
                    "grad_width": cfg.grad_width,
                    "grad_frac": cfg.grad_frac,
                    "accum_width": cfg.accum_width,
                    "accum_frac": cfg.accum_frac,
                    "optimizer_state_width": cfg.optimizer_state_width,
                    "optimizer_state_frac": cfg.optimizer_state_frac,
                    "rounding": cfg.rounding,
                    "saturation": cfg.saturation,
                    "lr_shift": c.lr_shift,
                    "grad_clip": c.grad_clip,
                    "momentum_shift": c.momentum_shift,
                    "train_samples": c.train_samples,
                    "val_samples": c.val_samples,
                    "test_samples": c.test_samples,
                    "val_accuracy": f"{c.val_accuracy:.6f}",
                    "test_accuracy": f"{c.test_accuracy:.6f}",
                    "sat_count": c.sat_count,
                    "zero_update_rate": f"{c.zero_update_rate:.6f}",
                    "rationale": c.rationale,
                }
            )


def write_plot(
    plot_path: Path,
    candidates: list[SweepCandidate],
    float_sgd_acc: float,
    float_best_acc: float,
) -> None:
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    stage_a = [c for c in candidates if c.stage == "A_width"]
    widths = [c.config.act_width for c in stage_a]
    accs = [c.test_accuracy * 100.0 for c in stage_a]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(widths, accs, marker="o", linewidth=2, label="Stage A Fixed-Point SGD (MSE)")

    # Plot best fixed-point configuration overall
    best = max(candidates, key=lambda c: c.val_accuracy)
    ax.scatter(
        [best.config.act_width],
        [best.test_accuracy * 100.0],
        color="tab:green",
        s=90,
        zorder=5,
        label=f"Best Fixed-Point ({best.name}: {best.test_accuracy*100:.2f}%)",
    )
    ax.axhline(
        float_sgd_acc * 100.0,
        color="tab:orange",
        linestyle="--",
        label=f"Float32 SGD Baseline ({float_sgd_acc*100:.2f}%)",
    )
    ax.axhline(
        float_best_acc * 100.0,
        color="tab:red",
        linestyle=":",
        label=f"Float32 Best Baseline ({float_best_acc*100:.2f}%)",
    )
    ax.set_xlabel("Activation / Weight Bit Width")
    ax.set_ylabel("MNIST Test Accuracy (%) (10,000 test images)")
    ax.set_title("FPGATrain Phase 1: Accuracy vs. Fixed-Point Bit Width")
    ax.set_xticks([8, 10, 12, 16])
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def render_report(
    *,
    report_path: Path,
    baselines: list[dict[str, Any]],
    candidates: list[SweepCandidate],
    best: SweepCandidate,
    checksums: dict[str, str],
    cmd: str,
    csv_rel: str,
    json_rel: str,
    plot_rel: str,
    target_status: str,
    diagnosis: str,
    train_samples: int,
    val_samples: int,
    test_samples: int,
    seed: int,
) -> None:
    float_sgd = next(b for b in baselines if b["name"] == "float32_sgd_mom_mse_subset")
    float_best_subset = max(
        (b for b in baselines if b["train_samples"] == train_samples),
        key=lambda b: b["test_accuracy"],
    )
    gap_sgd_pp = (float_sgd["test_accuracy"] - best.test_accuracy) * 100.0
    gap_best_subset_pp = (float_best_subset["test_accuracy"] - best.test_accuracy) * 100.0

    lines: list[str] = [
        "# FPGATrain Phase 1 Results",
        "",
        f"**Acceptance Status:** `{target_status}`",
        "",
        f"> {diagnosis}",
        "",
        "## 1. Benchmark Configuration & Provenance",
        "",
        "- **Model:** `784-64-10` MLP (`ReLU` hidden, `MSE` primary fixed-point loss)",
        f"- **Split (`seed={seed}`):** `{train_samples}` train / "
        f"`{val_samples}` validation / `{test_samples}` test",
        "- **MSE Target Scaling:** Normalized one-hot `1.0` quantized with saturation to "
        "`(act_width, act_frac)` (`min(1 << act_frac, 2^(act_width-1) - 1)`), negative = `0`.",
        "- **Exact Reproduction Command:**",
        "  ```bash",
        f"  {cmd}",
        "  ```",
        "",
        "### Dataset Checksums (SHA-256)",
        "",
        "| File | SHA-256 |",
        "|---|---|",
    ]
    for fname, sha in sorted(checksums.items()):
        lines.append(f"| `{fname}` | `{sha}` |")

    lines.extend(
        [
            "",
            "## 2. Float32 Baselines (PyTorch CPU)",
            "",
            "| Baseline | Optimizer | Loss | Train Samples | Val Acc | Test Acc (10k) | "
            "Provenance |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for b in baselines:
        lines.append(
            f"| `{b['name']}` | `{b['optimizer']}` (lr={b['lr']}, mom={b['momentum']}, "
            f"wd={b['weight_decay']}, drop={b['dropout']}, ep={b['epochs']}, bs={b['batch_size']}) "
            f"| `{b['loss']}` | {b['train_samples']} | {b['val_accuracy']*100:.2f}% | "
            f"{b['test_accuracy']*100:.2f}% | `{b['provenance']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Staged Fixed-Point Precision Sweep (Pure-Python Integer Reference)",
            "",
            "Staged search (Stages A–F) rather than exhaustive 512-candidate cross-product.",
            "",
            "| Stage | Candidate | W/F (act, w, grad, acc) | Rounding | Sat | LR Shift | "
            "Clip | Mom Shift | Val Acc | Test Acc | Sat Count | Zero-Upd Rate | Rationale |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for c in candidates:
        cfg = c.config
        wf_str = (
            f"({cfg.act_width},{cfg.act_frac}), ({cfg.weight_width},{cfg.weight_frac}), "
            f"({cfg.grad_width},{cfg.grad_frac}), ({cfg.accum_width},{cfg.accum_frac})"
        )
        lines.append(
            f"| `{c.stage}` | `{c.name}` | `{wf_str}` | `{cfg.rounding}` | "
            f"`{cfg.saturation}` | `{c.lr_shift}` | `{c.grad_clip}` | `{c.momentum_shift}` | "
            f"{c.val_accuracy*100:.2f}% | {c.test_accuracy*100:.2f}% | {c.sat_count} | "
            f"{c.zero_update_rate*100:.2f}% | {c.rationale} |"
        )

    lines.extend(
        [
            "",
            "## 4. Selected Default Fixed-Point Configuration & Gap Analysis",
            "",
            f"- **Selected candidate:** `{best.name}` (`stage={best.stage}`)",
            f"- **Test accuracy (10,000 images):** **{best.test_accuracy*100:.2f}%** "
            f"(val: {best.val_accuracy*100:.2f}%)",
            f"- **Gap to `Float32 SGD+momentum MSE` on {train_samples} train samples:** "
            f"{gap_sgd_pp:+.2f} percentage points",
            f"- **Gap to best `Float32` on {train_samples} train samples "
            f"(`{float_best_subset['name']}`):** {gap_best_subset_pp:+.2f} percentage points",
            f"- **Saturation events:** `{best.sat_count}`",
            f"- **Zero-update rate:** `{best.zero_update_rate*100:.2f}%`",
            "",
            "```python",
            f"config = {best.config!r}",
            "```",
            "",
            "## 5. Artifacts",
            "",
            f"- Sweep CSV: [`{csv_rel}`]({csv_rel})",
            f"- Sweep JSON: [`{json_rel}`]({json_rel})",
            f"- Accuracy vs. Bit-Width Plot: [`{plot_rel}`]({plot_rel})",
            "",
            f"![Accuracy vs Bit Width]({plot_rel})",
            "",
            "*(All RTL synthesis, LUT/FF/BRAM/DSP, timing, and board energy numbers remain "
            "`NOT MEASURED` / `PENDING` until Phases 2–6.)*",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run FPGATrain Phase 1 MNIST Float32 baselines and staged fixed-point sweep."
    )
    parser.add_argument("--train-samples", type=int, default=10000)
    parser.add_argument("--validation-samples", type=int, default=2000)
    parser.add_argument("--test-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=Path("docs/artifacts/phase1"))
    parser.add_argument("--report", type=Path, default=Path("docs/results.md"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te), checksums = load_mnist_splits(
        train_samples=args.train_samples,
        val_samples=args.validation_samples,
        test_samples=args.test_samples,
        seed=args.seed,
    )

    baselines: list[dict[str, Any]] = [
        run_float32_baseline(
            name="float32_sgd_mom_mse_subset",
            loss_kind="mse",
            opt_kind="sgd",
            lr=0.08,
            momentum=0.9,
            weight_decay=1e-4,
            dropout=0.0,
            epochs=30,
            batch_size=64,
            x_tr=x_tr,
            y_tr=y_tr,
            x_va=x_va,
            y_va=y_va,
            x_te=x_te,
            y_te=y_te,
            seed=args.seed,
        ),
        run_float32_baseline(
            name="float32_adam_mse_subset",
            loss_kind="mse",
            opt_kind="adam",
            lr=2e-3,
            momentum=0.0,
            weight_decay=1e-4,
            dropout=0.0,
            epochs=30,
            batch_size=64,
            x_tr=x_tr,
            y_tr=y_tr,
            x_va=x_va,
            y_va=y_va,
            x_te=x_te,
            y_te=y_te,
            seed=args.seed,
        ),
        run_float32_baseline(
            name="float32_adamw_drop_ce_subset",
            loss_kind="ce",
            opt_kind="adamw",
            lr=3e-3,
            momentum=0.0,
            weight_decay=1e-4,
            dropout=0.15,
            epochs=60,
            batch_size=64,
            x_tr=x_tr,
            y_tr=y_tr,
            x_va=x_va,
            y_va=y_va,
            x_te=x_te,
            y_te=y_te,
            seed=args.seed,
        ),
    ]

    # Also evaluate full 58,000-sample Float32 Adam CE baseline if subset < 58000
    if args.train_samples < 58000:
        (x_tr_f, y_tr_f), (x_va_f, y_va_f), (x_te_f, y_te_f), _ = load_mnist_splits(
            train_samples=58000,
            val_samples=2000,
            test_samples=args.test_samples,
            seed=args.seed,
        )
        baselines.append(
            run_float32_baseline(
                name="float32_adam_ce_full58k",
                loss_kind="ce",
                opt_kind="adam",
                lr=2e-3,
                momentum=0.0,
                weight_decay=1e-4,
                dropout=0.0,
                epochs=30,
                batch_size=64,
                x_tr=x_tr_f,
                y_tr=y_tr_f,
                x_va=x_va_f,
                y_va=y_va_f,
                x_te=x_te_f,
                y_te=y_te_f,
                seed=args.seed,
            )
        )

    for b in baselines:
        print(
            f"[Baseline] {b['name']} test={b['test_accuracy']*100:.2f}% "
            f"val={b['val_accuracy']*100:.2f}% ({b['elapsed_s']}s, {b['provenance']})",
            flush=True,
        )

    search = PrecisionSearch(
        layers=[784, 64, 10],
        seed=args.seed,
        batch_size=args.batch_size,
        epochs=args.epochs,
    )
    t_sweep = time.perf_counter()

    def _log_cand(c: SweepCandidate) -> None:
        dt = time.perf_counter() - t_sweep
        print(
            f"[{dt:6.1f}s] {c.stage} | {c.name} | val={c.val_accuracy*100:.2f}% "
            f"test={c.test_accuracy*100:.2f}% sat={c.sat_count} "
            f"zero_upd={c.zero_update_rate*100:.1f}%",
            flush=True,
        )

    candidates = search.run_staged(
        x_tr,
        [int(v) for v in y_tr],
        x_va,
        [int(v) for v in y_va],
        x_te,
        [int(v) for v in y_te],
        max_workers=args.workers,
        include_stage_f=True,
        on_candidate_done=_log_cand,
    )
    best = max(candidates, key=lambda c: c.val_accuracy)

    # Check acceptance criteria strictly and honestly
    float_sgd = baselines[0]["test_accuracy"]
    best_subset_float = max(
        b["test_accuracy"] for b in baselines if b["train_samples"] == args.train_samples
    )
    float_overall_max = max(b["test_accuracy"] for b in baselines)
    gap_to_sgd = float_sgd - best.test_accuracy

    if best_subset_float >= 0.97 and (best_subset_float - best.test_accuracy) <= 0.01:
        target_status = "TARGET MET"
        diagnosis = (
            f"Representative split ({args.train_samples} train / {args.test_samples} test): "
            f"Float32 >= 97% ({best_subset_float*100:.2f}%) and best fixed-point "
            f"{best.test_accuracy*100:.2f}% is within 1.0 pp."
        )
    else:
        target_status = "TARGET NOT MET"
        diagnosis = (
            f"Honest gate evaluation on {args.train_samples} train / {args.test_samples} test: "
            f"best Float32 on {args.train_samples} samples reached {best_subset_float*100:.2f}% "
            f"(full-58k Float32 Adam CE reaches {float_overall_max*100:.2f}% >= 97%), and best "
            f"fixed-point ({best.name}) reached {best.test_accuracy*100:.2f}% "
            f"(gap to {args.train_samples}-sample Float32 SGD MSE = {gap_to_sgd*100:+.2f} pp)."
        )

    out_dir = args.output_dir
    csv_path = out_dir / "mnist_precision_sweep.csv"
    json_path = out_dir / "mnist_precision_sweep.json"
    plot_path = out_dir / "accuracy_vs_bitwidth.png"

    write_csv(csv_path, candidates)
    write_plot(plot_path, candidates, float_sgd, best_subset_float)

    cmd = (
        f"python scripts/run_mnist_reference_benchmark.py "
        f"--train-samples {args.train_samples} "
        f"--validation-samples {args.validation_samples} "
        f"--test-samples {args.test_samples} "
        f"--seed {args.seed} --epochs {args.epochs} --batch-size {args.batch_size}"
    )

    payload = {
        "status": target_status,
        "diagnosis": diagnosis,
        "command": cmd,
        "seed": args.seed,
        "split": {
            "train_samples": args.train_samples,
            "validation_samples": args.validation_samples,
            "test_samples": args.test_samples,
        },
        "dataset_checksums": checksums,
        "float32_baselines": baselines,
        "best_candidate": best.to_dict(),
        "candidates": [c.to_dict() for c in candidates],
        "selected_default_config": asdict(best.config),
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Relative paths from docs/results.md
    rel_base = args.report.parent
    csv_rel = csv_path.relative_to(rel_base).as_posix()
    json_rel = json_path.relative_to(rel_base).as_posix()
    plot_rel = plot_path.relative_to(rel_base).as_posix()

    render_report(
        report_path=args.report,
        baselines=baselines,
        candidates=candidates,
        best=best,
        checksums=checksums,
        cmd=cmd,
        csv_rel=csv_rel,
        json_rel=json_rel,
        plot_rel=plot_rel,
        target_status=target_status,
        diagnosis=diagnosis,
        train_samples=args.train_samples,
        val_samples=args.validation_samples,
        test_samples=args.test_samples,
        seed=args.seed,
    )

    print(f"STATUS: {target_status}", flush=True)
    print(diagnosis, flush=True)
    print(f"Artifacts: csv={csv_path}, json={json_path}, plot={plot_path}, report={args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
