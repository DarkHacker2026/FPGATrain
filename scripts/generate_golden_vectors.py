# SPDX-License-Identifier: Apache-2.0
"""Generate deterministic golden test vectors from canonical Python reference."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from fpgatrain.quant import FixedPointConfig, LfsrPrng, requantize
from fpgatrain.reference import (
    MlpTrainerRef,
    PrecisionControllerRef,
    ReplayBufferRef,
    TaskGateRef,
    TrainControllerRef,
    dense_backward_rtl,
    dense_forward,
    mac_step,
    momentum_step_rtl,
    momentum_weight_update_rtl,
    mse_loss_and_grad_from_targets,
    pow2_scale_rtl,
    relu,
    relu_grad,
    sgd_step_rtl,
)


def gen_lfsr_vectors(width: int = 16, seed: int = 0xA5A5, count: int = 10000) -> dict[str, Any]:
    prng = LfsrPrng(width=width, seed=seed)
    words = [prng.next_word() for _ in range(count)]
    return {"width": width, "seed": seed, "words": words}


def gen_stoch_round_vectors(
    *,
    in_width: int = 20,
    out_width: int = 16,
    shift: int = 4,
    rounding: str = "stochastic",
    saturation: bool = True,
    lfsr_width: int = 16,
    seed: int = 0xA5A5,
    count: int = 10000,
) -> list[dict[str, Any]]:
    rng = random.Random(20261128 + in_width * 31 + out_width * 17 + shift * 7)
    prng = LfsrPrng(width=lfsr_width, seed=seed)
    lo_in = -(1 << (in_width - 1))
    hi_in = (1 << (in_width - 1)) - 1
    vectors: list[dict[str, Any]] = []
    for _ in range(count):
        x = rng.randint(lo_in, hi_in)
        before = prng.words_consumed
        out, sat = requantize(
            x,
            in_frac=shift,
            out_width=out_width,
            out_frac=0,
            rounding=rounding,
            saturation=saturation,
            prng=prng,
            return_sat=True,
        )
        vectors.append(
            {
                "in_data": x,
                "out_data": out,
                "sat_flag": int(sat),
                "words_consumed": prng.words_consumed - before,
            }
        )
    return vectors


def gen_mac_vectors(
    *,
    a_width: int = 8,
    a_frac: int = 4,
    b_width: int = 8,
    b_frac: int = 4,
    acc_width: int = 20,
    acc_frac: int = 8,
    rounding: str = "nearest",
    saturation: bool = True,
    lfsr_width: int = 16,
    seed: int = 0xA5A5,
    count: int = 10000,
) -> list[dict[str, Any]]:
    rng = random.Random(20261129 + acc_width * 13 + acc_frac * 5)
    prng = LfsrPrng(width=lfsr_width, seed=seed)
    lo_a, hi_a = -(1 << (a_width - 1)), (1 << (a_width - 1)) - 1
    lo_b, hi_b = -(1 << (b_width - 1)), (1 << (b_width - 1)) - 1
    prod_frac = a_frac + b_frac

    acc = 0
    sticky = False
    vectors: list[dict[str, Any]] = []
    for idx in range(count):
        a = rng.randint(lo_a, hi_a)
        b = rng.randint(lo_b, hi_b)
        clear_acc = 1 if (idx % 5 == 0) else 0
        last = 1 if (idx % 5 == 4) else 0
        if clear_acc:
            acc = 0
            sticky = False
        before = prng.words_consumed
        acc, sat = mac_step(
            acc,
            a,
            b,
            prod_frac=prod_frac,
            accum_width=acc_width,
            accum_frac=acc_frac,
            rounding=rounding,
            saturation=saturation,
            prng=prng,
        )
        sticky = sticky or sat
        vectors.append(
            {
                "a": a,
                "b": b,
                "clear_acc": clear_acc,
                "last": last,
                "out_data": acc,
                "overflow": int(sticky),
                "saturated": int(saturation and sticky),
                "words_consumed": prng.words_consumed - before,
            }
        )
        if last:
            sticky = False
    return vectors


def gen_relu_vectors(width: int = 16, count: int = 10000) -> list[dict[str, Any]]:
    rng = random.Random(20261129 + width * 101)
    lo, hi = -(1 << (width - 1)), (1 << (width - 1)) - 1
    xs = [rng.randint(lo, hi) for _ in range(count)]
    ys = relu(xs)
    return [{"in_data": x, "out_data": y} for x, y in zip(xs, ys, strict=True)]


def gen_relu_grad_vectors(width: int = 16, count: int = 10000) -> list[dict[str, Any]]:
    rng = random.Random(20261129 + width * 211)
    lo, hi = -(1 << (width - 1)), (1 << (width - 1)) - 1
    acts = [rng.randint(lo, hi) for _ in range(count)]
    grads = [rng.randint(lo, hi) for _ in range(count)]
    outs = relu_grad(grads, acts)
    return [
        {"forward_act": a, "grad_in": g, "grad_out": o}
        for a, g, o in zip(acts, grads, outs, strict=True)
    ]


def gen_dense_fwd_vectors(
    *,
    in_dim: int = 5,
    out_dim: int = 3,
    count_passes: int = 500,
) -> list[dict[str, Any]]:
    cfg = FixedPointConfig(
        act_width=16,
        act_frac=10,
        weight_width=16,
        weight_frac=10,
        grad_width=16,
        grad_frac=12,
        accum_width=38,
        accum_frac=20,
        optimizer_state_width=16,
        optimizer_state_frac=12,
        rounding="stochastic",
        saturation=True,
        stochastic_seed=0xA5A5,
        stochastic_lfsr_width=16,
    )
    rng = random.Random(20261129 + in_dim * 17 + out_dim * 31)
    prng = LfsrPrng(width=16, seed=0xA5A5)
    lo, hi = -(1 << 13), (1 << 13) - 1
    vectors: list[dict[str, Any]] = []
    for _ in range(count_passes):
        w = [[rng.randint(lo, hi) for _ in range(in_dim)] for _ in range(out_dim)]
        b = [rng.randint(lo, hi) for _ in range(out_dim)]
        x = [rng.randint(lo, hi) for _ in range(in_dim)]
        before = prng.words_consumed
        y, sat_cnt = dense_forward(x, w, b, cfg, prng=prng)
        vectors.append(
            {
                "x": x,
                "w": w,
                "b": b,
                "y": y,
                "sat_count": sat_cnt,
                "words_consumed": prng.words_consumed - before,
            }
        )
    return vectors


def gen_loss_grad_vectors(count_seqs: int = 1000) -> list[dict[str, Any]]:
    rng = random.Random(20261129 + 10 * 19 + 16 * 7 + 1)
    prng = LfsrPrng(width=16, seed=0xA5A5)
    vectors: list[dict[str, Any]] = []
    for _ in range(count_seqs):
        preds = [rng.randint(-(1 << 14), (1 << 14) - 1) for _ in range(10)]
        lbl = rng.randrange(10)
        targs = [2048 if c == lbl else 0 for c in range(10)]
        before = prng.words_consumed
        grads, grad_sats, loss, loss_sat = mse_loss_and_grad_from_targets(
            preds,
            targs,
            pred_frac=10,
            target_frac=10,
            grad_width=16,
            grad_frac=12,
            loss_width=38,
            loss_frac=20,
            rounding="stochastic",
            saturation=True,
            scale_2x=True,
            prng=prng,
        )
        vectors.append(
            {
                "preds": preds,
                "targets": targs,
                "grads": grads,
                "loss": loss,
                "sat_flag": int(loss_sat or any(grad_sats)),
                "words_consumed": prng.words_consumed - before,
            }
        )
    return vectors


def gen_dense_bwd_vectors(
    *,
    in_dim: int = 4,
    out_dim: int = 3,
    p_lanes: int = 2,
    count_passes: int = 300,
) -> list[dict[str, Any]]:
    rng = random.Random(20261129 + in_dim * 23 + out_dim * 37 + p_lanes * 11)
    prng = LfsrPrng(width=16, seed=0xA5A5)
    vectors: list[dict[str, Any]] = []
    for _ in range(count_passes):
        w = [
            [rng.randint(-(1 << 13), (1 << 13) - 1) for _ in range(in_dim)]
            for _ in range(out_dim)
        ]
        x = [rng.randint(-(1 << 13), (1 << 13) - 1) for _ in range(in_dim)]
        g = [rng.randint(-(1 << 13), (1 << 13) - 1) for _ in range(out_dim)]
        before = prng.words_consumed
        wg, gin, wgs, gins = dense_backward_rtl(
            g,
            x,
            w,
            act_frac=10,
            weight_frac=10,
            grad_out_frac=12,
            grad_in_width=16,
            grad_in_frac=12,
            weight_grad_width=16,
            weight_grad_frac=12,
            accum_width=38,
            accum_frac=22,
            p_lanes=p_lanes,
            rounding="stochastic",
            saturation=True,
            prng=prng,
        )
        vectors.append(
            {
                "x": x,
                "g": g,
                "w": w,
                "weight_grad": wg,
                "grad_in": gin,
                "weight_grad_sat_flag": int(wgs),
                "grad_in_sat_flag": int(gins),
                "words_consumed": prng.words_consumed - before,
            }
        )
    return vectors


def gen_pow2_scale_vectors(count: int = 2000) -> list[dict[str, Any]]:
    rng = random.Random(20261129 + 16 * 13 + 16 * 7 - 7 * 3 + 1)
    prng = LfsrPrng(width=16, seed=0xA5A5)
    vectors: list[dict[str, Any]] = []
    for _ in range(count):
        x = rng.randint(-(1 << 15), (1 << 15) - 1)
        before = prng.words_consumed
        y, sat = pow2_scale_rtl(
            x,
            in_frac=12,
            out_width=16,
            out_frac=10,
            scale_shift=-7,
            rounding="stochastic",
            saturation=True,
            prng=prng,
        )
        vectors.append(
            {
                "in_data": x,
                "out_data": y,
                "sat_flag": int(sat),
                "words_consumed": prng.words_consumed - before,
            }
        )
    return vectors


def gen_sgd_update_vectors(count: int = 2000) -> list[dict[str, Any]]:
    rng = random.Random(20261129 + 16 * 17 - 7 * 5 + 1)
    prng = LfsrPrng(width=16, seed=0xA5A5)
    vectors: list[dict[str, Any]] = []
    for i in range(count):
        w = rng.randint(-(1 << 15), (1 << 15) - 1)
        g = rng.randint(-(1 << 15), (1 << 15) - 1)
        frz = i % 19 == 0
        before = prng.words_consumed
        w_out, sat = sgd_step_rtl(
            w,
            g,
            weight_width=16,
            weight_frac=10,
            grad_frac=12,
            lr_shift=-7,
            freeze=frz,
            rounding="stochastic",
            saturation=True,
            prng=prng,
        )
        vectors.append(
            {
                "weight_in": w,
                "grad_in": g,
                "freeze": int(frz),
                "weight_out": w_out,
                "sat_flag": int(sat),
                "words_consumed": prng.words_consumed - before,
            }
        )
    return vectors


def gen_momentum_vectors(count: int = 2000) -> list[dict[str, Any]]:
    rng = random.Random(20261129 + 22 * 19 + 1 * 7 - 7 * 3 + 1)
    prng = LfsrPrng(width=16, seed=0xA5A5)
    vectors: list[dict[str, Any]] = []
    for i in range(count):
        m = rng.randint(-(1 << 21), (1 << 21) - 1)
        g = rng.randint(-(1 << 15), (1 << 15) - 1)
        frz = i % 19 == 0
        before = prng.words_consumed
        m_out, sat = momentum_step_rtl(
            m,
            g,
            opt_state_width=22,
            opt_state_frac=14,
            grad_frac=12,
            lr_shift=-7,
            momentum_shift=1,
            freeze=frz,
            rounding="stochastic",
            saturation=True,
            prng=prng,
        )
        w_tmp, _ = momentum_weight_update_rtl(
            0,
            m_out,
            weight_width=16,
            weight_frac=10,
            opt_state_frac=14,
            freeze=frz,
            rounding="stochastic",
            saturation=True,
            prng=prng,
        )
        vectors.append(
            {
                "momentum_in": m,
                "grad_in": g,
                "freeze": int(frz),
                "momentum_out": m_out,
                "weight_step_example": w_tmp,
                "sat_flag": int(sat),
                "words_consumed": prng.words_consumed - before,
            }
        )
    return vectors


def gen_precision_ctl_vectors(count: int = 2000) -> list[dict[str, Any]]:
    ref = PrecisionControllerRef()
    rng = random.Random(20261129 + 2 * 13 + 1 + 2 * 7)
    vectors: list[dict[str, Any]] = []
    for i in range(count):
        loss_v = rng.randint(0, 2000)
        gmax = 0xFFFF if (i % 97 == 0) else rng.randint(0, 4000)
        sat_c = rng.randint(0, 128)
        zero_c = rng.randint(0, 1024)
        wchg_c = rng.randint(0, 1024)
        ta = i % 23 == 0
        tid = rng.randrange(4)
        res = ref.step(
            loss_value=loss_v,
            grad_abs_max=gmax,
            saturation_count=sat_c,
            zero_update_count=zero_c,
            weight_change_count=wchg_c,
            task_adapt=ta,
            task_id=tid,
        )
        vectors.append(
            {
                "loss_value": loss_v,
                "grad_abs_max": gmax,
                "saturation_count": sat_c,
                "zero_update_count": zero_c,
                "weight_change_count": wchg_c,
                "task_adapt": int(ta),
                "task_id": tid,
                "lr_shift": res[0],
                "rounding_mode": res[1],
                "freeze_mask": res[2],
                "precision_profile": res[3],
                "replay_enable": int(res[4]),
                "policy_changed": int(res[5]),
                "error": int(res[6]),
            }
        )
    return vectors


def gen_replay_buf_vectors(count: int = 2000) -> list[dict[str, Any]]:
    ref = ReplayBufferRef(depth=16, sample_width=16, lfsr_width=16, seed=0xA5A5)
    rng = random.Random(20261129 + 16 * 17 + 16 * 7 + 16)
    vectors: list[dict[str, Any]] = []
    for i in range(count):
        do_clr = i % 500 == 499
        do_wr = rng.random() < 0.6
        do_rd = rng.random() < 0.6
        rd_rand = rng.random() < 0.5
        wr_d = rng.randint(0, 0xFFFF)
        rd_a = rng.randrange(16)
        rd_v, rd_d, cnt, full, empty = ref.step(
            wr_valid=do_wr and not do_clr,
            wr_data=wr_d,
            rd_req_valid=do_rd and not do_clr,
            rd_addr=rd_a,
            rd_rand=rd_rand,
            clear=do_clr,
        )
        vectors.append(
            {
                "clear": int(do_clr),
                "wr_valid": int(do_wr),
                "wr_data": wr_d,
                "rd_req_valid": int(do_rd),
                "rd_addr": rd_a,
                "rd_rand": int(rd_rand),
                "rd_valid": int(rd_v),
                "rd_data": rd_d,
                "count": cnt,
                "full": int(full),
                "empty": int(empty),
            }
        )
    return vectors


def gen_task_gate_vectors(count: int = 2000) -> list[dict[str, Any]]:
    ref = TaskGateRef(num_layers=2, base_lr_shift=7, lr_shift_min=4, lr_shift_max=10)
    rng = random.Random(20261129 + 2 * 29 + 4 * 7)
    vectors: list[dict[str, Any]] = []
    for _ in range(count):
        tid = rng.randrange(4)
        adapt = rng.random() < 0.8
        off = rng.randint(-8, 7)
        fmask = rng.randrange(4)
        rep = rng.random() < 0.5
        res = ref.step(
            task_id=tid,
            adapt_en=adapt,
            lr_offset=off,
            freeze_mask_in=fmask,
            replay_en_in=rep,
        )
        vectors.append(
            {
                "task_id": tid,
                "adapt_en": int(adapt),
                "lr_offset": off,
                "freeze_mask_in": fmask,
                "replay_en_in": int(rep),
                "freeze_mask": res[0],
                "lr_shift": res[1],
                "replay_enable": int(res[2]),
                "policy_changed": int(res[3]),
            }
        )
    return vectors


def gen_train_ctrl_vectors(count_passes: int = 200) -> list[dict[str, Any]]:
    ref = TrainControllerRef(num_layers=2, in_dim=4, hidden_dim=4, out_dim=3, batch_size=2)
    rng = random.Random(20261129 + 2 * 17 + 4 * 7 + 2 * 31)
    vectors: list[dict[str, Any]] = []
    for p_idx in range(count_passes):
        if p_idx % 10 == 0:
            ref.configure(
                freeze=(rng.random() < 0.2),
                task_id=rng.randrange(4),
                adapt_en=(rng.random() < 0.7),
                replay_en=(rng.random() < 0.5),
                use_momentum=(rng.random() < 0.5),
            )
        samples: list[dict[str, Any]] = [
            {
                "x": [rng.randint(0, 65535) for _ in range(4)],
                "y": [rng.randint(0, 65535) for _ in range(3)],
                "preds": [rng.randint(0, 65535) for _ in range(3)],
                "loss_data": rng.randint(0, 65535),
                "fwd_sat": rng.random() < 0.1,
                "loss_sat": rng.random() < 0.05,
                "bwd_sat": rng.random() < 0.1,
                "wg_sat": rng.random() < 0.1,
                "mom_sat": rng.random() < 0.1,
                "opt_sat": rng.random() < 0.1,
                "rep_wr_ready": rng.random() < 0.9,
                "rep_full": rng.random() < 0.1,
                "grad_abs_max": rng.randint(0, 4000),
                "zero_update_count": rng.randint(0, 200),
                "weight_change_count": rng.randint(0, 200),
                "pc_policy_changed": rng.random() < 0.1,
                "pc_error": rng.random() < 0.02,
            }
            for _ in range(2)
        ]
        res = ref.run_pass(samples)
        vectors.append({"samples": samples, "result": res})
    return vectors


def gen_mlp_trainer_vectors(count: int = 200) -> list[dict[str, Any]]:
    ref = MlpTrainerRef(num_layers=2, in_dim=4, hidden_dim=4, out_dim=3, batch_size=1)
    rng = random.Random(20261129 + 2 * 4 * 4 * 3 + 1)
    for addr in range(4 * 4 + 3 * 4):
        ref.write_weight(addr, rng.randint(-512, 512))
    for addr in range(4 + 3):
        ref.write_bias(addr, rng.randint(-256, 256))
    ref.configure(freeze=False, task_id=0, adapt_en=False, replay_en=True, use_momentum=True)
    vectors: list[dict[str, Any]] = []
    for _ in range(count):
        x = [rng.randint(-1024, 1024) for _ in range(4)]
        y = [rng.randint(-1024, 1024) for _ in range(3)]
        res = ref.run_pass([(x, y)])
        vectors.append(
            {
                "x": x,
                "y": y,
                "preds": res["preds"][0],
                "loss": res["losses"][0],
                "fwd_sat_flag": int(res["fwd_sat_flag"]),
                "bwd_sat_flag": int(res["bwd_sat_flag"]),
                "opt_sat_flag": int(res["opt_sat_flag"]),
                "replay_full_flag": int(res["replay_full_flag"]),
                "policy_changed": int(res["policy_changed"]),
            }
        )
    return vectors


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate golden vectors for cocotb tests.")
    parser.add_argument("--out-dir", type=Path, default=Path("build/golden"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "ft_lfsr.json").write_text(
        json.dumps(gen_lfsr_vectors()), encoding="utf-8"
    )
    (args.out_dir / "ft_stoch_round.json").write_text(
        json.dumps(gen_stoch_round_vectors()), encoding="utf-8"
    )
    (args.out_dir / "ft_fx_mac.json").write_text(
        json.dumps(gen_mac_vectors()), encoding="utf-8"
    )
    (args.out_dir / "ft_relu.json").write_text(
        json.dumps(gen_relu_vectors()), encoding="utf-8"
    )
    (args.out_dir / "ft_relu_grad.json").write_text(
        json.dumps(gen_relu_grad_vectors()), encoding="utf-8"
    )
    (args.out_dir / "ft_dense_fwd.json").write_text(
        json.dumps(gen_dense_fwd_vectors()), encoding="utf-8"
    )
    (args.out_dir / "ft_loss_grad.json").write_text(
        json.dumps(gen_loss_grad_vectors()), encoding="utf-8"
    )
    (args.out_dir / "ft_dense_bwd.json").write_text(
        json.dumps(gen_dense_bwd_vectors()), encoding="utf-8"
    )
    (args.out_dir / "ft_pow2_scale.json").write_text(
        json.dumps(gen_pow2_scale_vectors()), encoding="utf-8"
    )
    (args.out_dir / "ft_sgd_update.json").write_text(
        json.dumps(gen_sgd_update_vectors()), encoding="utf-8"
    )
    (args.out_dir / "ft_momentum.json").write_text(
        json.dumps(gen_momentum_vectors()), encoding="utf-8"
    )
    (args.out_dir / "ft_precision_ctl.json").write_text(
        json.dumps(gen_precision_ctl_vectors()), encoding="utf-8"
    )
    (args.out_dir / "ft_replay_buf.json").write_text(
        json.dumps(gen_replay_buf_vectors()), encoding="utf-8"
    )
    (args.out_dir / "ft_task_gate.json").write_text(
        json.dumps(gen_task_gate_vectors()), encoding="utf-8"
    )
    (args.out_dir / "ft_train_ctrl.json").write_text(
        json.dumps(gen_train_ctrl_vectors()), encoding="utf-8"
    )
    (args.out_dir / "ft_mlp_trainer.json").write_text(
        json.dumps(gen_mlp_trainer_vectors()), encoding="utf-8"
    )
    print(f"Golden vectors written to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
