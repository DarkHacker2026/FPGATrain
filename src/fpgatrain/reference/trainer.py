# SPDX-License-Identifier: Apache-2.0
"""Bit-exact end-to-end MLP trainer reference matching ``rtl/ft_mlp_trainer.v``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from fpgatrain.quant.fixed_point import FixedPointConfig
from fpgatrain.quant.stochastic import LfsrPrng
from fpgatrain.reference.activation import relu, relu_grad
from fpgatrain.reference.backward import dense_backward_rtl
from fpgatrain.reference.control import (
    PrecisionControllerRef,
    ReplayBufferRef,
    TaskGateRef,
)
from fpgatrain.reference.dense import dense_forward
from fpgatrain.reference.loss import mse_loss_and_grad_from_targets
from fpgatrain.reference.update import (
    momentum_step_rtl,
    momentum_weight_update_rtl,
    sgd_step_rtl,
)


def rtl_stream_seed(root_seed: int, offset: int, lfsr_width: int) -> int:
    """Deterministic compile-time-compatible LFSR stream seed matching RTL."""
    mask = (1 << lfsr_width) - 1
    s = ((root_seed ^ offset) & 0xFFFFFFFF) & mask
    return s if s != 0 else 1


@dataclass
class MlpTrainerRef:
    """Bit-exact Python reference for ``rtl/ft_mlp_trainer.v``."""

    num_layers: int = 2
    in_dim: int = 4
    hidden_dim: int = 4
    out_dim: int = 3
    p_lanes: int = 1
    batch_size: int = 1

    act_width: int = 16
    act_frac: int = 10
    weight_width: int = 16
    weight_frac: int = 10
    grad_width: int = 16
    grad_frac: int = 12
    acc_width: int = 38
    acc_frac_fwd: int = 20
    acc_frac_bwd: int = 22
    opt_state_width: int = 22
    opt_state_frac: int = 14
    loss_width: int = 16
    loss_frac: int = 10

    use_bias: bool = True
    scale_2x: bool = True
    lr_shift: int = -7
    momentum_shift: int = 1
    rounding: str = "stochastic"
    saturation: bool = True
    adapt_enable: bool = False

    replay_depth: int = 16
    sample_width: int = 16
    lfsr_width: int = 16
    seed: int = 0xA5A5

    w0: list[list[int]] = field(init=False)
    w1: list[list[int]] = field(init=False)
    b0: list[int] = field(init=False)
    b1: list[int] = field(init=False)
    vw0: list[list[int]] = field(init=False)
    vw1: list[list[int]] = field(init=False)
    vb0: list[int] = field(init=False)
    vb1: list[int] = field(init=False)

    prng_fwd0: LfsrPrng = field(init=False)
    prng_fwd1: LfsrPrng = field(init=False)
    prng_loss: LfsrPrng = field(init=False)
    prng_bwd1: LfsrPrng = field(init=False)
    prng_bwd0: LfsrPrng = field(init=False)
    prng_mom: LfsrPrng = field(init=False)
    prng_sgd: LfsrPrng = field(init=False)

    task_gate: TaskGateRef = field(init=False)
    precision_ctl: PrecisionControllerRef = field(init=False)
    replay_buf: ReplayBufferRef = field(init=False)

    freeze_cfg: bool = field(init=False, default=False)
    task_id_cfg: int = field(init=False, default=0)
    adapt_en_cfg: bool = field(init=False, default=False)
    replay_en_cfg: bool = field(init=False, default=False)
    use_momentum_cfg: bool = field(init=False, default=False)
    freeze_mask: int = field(init=False, default=0)
    policy_changed: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self.reset()

    @property
    def out0(self) -> int:
        return self.hidden_dim if self.num_layers == 2 else self.out_dim

    @property
    def total_weights(self) -> int:
        if self.num_layers == 1:
            return self.out_dim * self.in_dim
        return self.hidden_dim * self.in_dim + self.out_dim * self.hidden_dim

    @property
    def total_biases(self) -> int:
        if self.num_layers == 1:
            return self.out_dim
        return self.hidden_dim + self.out_dim

    def reset(self) -> None:
        self.w0 = [[0] * self.in_dim for _ in range(self.out0)]
        self.w1 = [[0] * self.hidden_dim for _ in range(self.out_dim)]
        self.b0 = [0] * self.out0
        self.b1 = [0] * self.out_dim
        self.vw0 = [[0] * self.in_dim for _ in range(self.out0)]
        self.vw1 = [[0] * self.hidden_dim for _ in range(self.out_dim)]
        self.vb0 = [0] * self.out0
        self.vb1 = [0] * self.out_dim

        w = self.lfsr_width
        s = self.seed
        self.prng_fwd0 = LfsrPrng(w, rtl_stream_seed(s, 0x1111, w))
        self.prng_fwd1 = LfsrPrng(w, rtl_stream_seed(s, 0x2222, w))
        self.prng_loss = LfsrPrng(w, rtl_stream_seed(s, 0x3333, w))
        self.prng_bwd1 = LfsrPrng(w, rtl_stream_seed(s, 0x4444, w))
        self.prng_bwd0 = LfsrPrng(w, rtl_stream_seed(s, 0x5555, w))
        self.prng_mom = LfsrPrng(w, rtl_stream_seed(s, 0x6666, w))
        self.prng_sgd = LfsrPrng(w, rtl_stream_seed(s, 0x7777, w))

        self.task_gate = TaskGateRef(num_layers=self.num_layers)
        self.precision_ctl = PrecisionControllerRef(
            num_layers=self.num_layers, adapt_enable=self.adapt_enable
        )
        self.replay_buf = ReplayBufferRef(
            depth=self.replay_depth,
            sample_width=self.sample_width,
            lfsr_width=self.lfsr_width,
            seed=rtl_stream_seed(self.seed, 0x8888, self.lfsr_width),
        )
        self.freeze_cfg = False
        self.task_id_cfg = 0
        self.adapt_en_cfg = False
        self.replay_en_cfg = False
        self.use_momentum_cfg = False
        self.freeze_mask = 0
        self.policy_changed = False

    def write_weight(self, addr: int, val: int) -> None:
        w0_size = self.out0 * self.in_dim
        if addr < w0_size:
            o, i = divmod(addr, self.in_dim)
            self.w0[o][i] = val
        else:
            o, i = divmod(addr - w0_size, self.hidden_dim)
            self.w1[o][i] = val

    def read_weight(self, addr: int) -> int:
        w0_size = self.out0 * self.in_dim
        if addr < w0_size:
            o, i = divmod(addr, self.in_dim)
            return self.w0[o][i]
        o, i = divmod(addr - w0_size, self.hidden_dim)
        return self.w1[o][i]

    def write_bias(self, addr: int, val: int) -> None:
        if addr < self.out0:
            self.b0[addr] = val
        else:
            self.b1[addr - self.out0] = val

    def read_bias(self, addr: int) -> int:
        if addr < self.out0:
            return self.b0[addr]
        return self.b1[addr - self.out0]

    def configure(
        self,
        *,
        freeze: bool,
        task_id: int,
        adapt_en: bool,
        replay_en: bool,
        use_momentum: bool,
    ) -> None:
        self.freeze_cfg = bool(freeze)
        self.task_id_cfg = task_id & 0x3
        self.adapt_en_cfg = bool(adapt_en)
        self.replay_en_cfg = bool(replay_en)
        self.use_momentum_cfg = bool(use_momentum)
        fmask, _, _, chg = self.task_gate.step(
            task_id=self.task_id_cfg,
            adapt_en=self.adapt_en_cfg,
            lr_offset=0,
            freeze_mask_in=0,
            replay_en_in=self.replay_en_cfg,
        )
        if not self.adapt_enable:
            self.freeze_mask = fmask
        self.policy_changed = chg

    def _fwd_cfg(self) -> FixedPointConfig:
        return FixedPointConfig(
            act_width=self.act_width,
            act_frac=self.act_frac,
            weight_width=self.weight_width,
            weight_frac=self.weight_frac,
            grad_width=self.grad_width,
            grad_frac=self.grad_frac,
            accum_width=self.acc_width,
            accum_frac=self.acc_frac_fwd,
            optimizer_state_width=self.opt_state_width,
            optimizer_state_frac=self.opt_state_frac,
            rounding=self.rounding,  # type: ignore[arg-type]
            saturation=self.saturation,
            stochastic_seed=self.seed,
            stochastic_lfsr_width=self.lfsr_width,
        )

    def run_pass(self, samples: list[tuple[list[int], list[int]]]) -> dict[str, Any]:
        """Run one full ``batch_size`` training pass matching RTL bit-for-bit."""
        if len(samples) != self.batch_size:
            raise ValueError(f"Expected {self.batch_size} samples, got {len(samples)}")

        fwd_sat_flag = False
        bwd_sat_flag = False
        opt_sat_flag = False
        replay_full_flag = False
        policy_changed = self.policy_changed
        self.policy_changed = False
        error = False
        sat_cnt = 0

        preds_all: list[list[int]] = []
        losses_all: list[int] = []
        cfg_fwd = self._fwd_cfg()

        for x, y in samples:
            # 3-5. Forward
            b0_in = self.b0 if self.use_bias else None
            z0, s0 = dense_forward(x, self.w0, b0_in, cfg_fwd, prng=self.prng_fwd0)
            if s0 > 0:
                fwd_sat_flag = True
                sat_cnt += 1

            if self.num_layers == 2:
                h0 = relu(z0)
                b1_in = self.b1 if self.use_bias else None
                preds, s1 = dense_forward(h0, self.w1, b1_in, cfg_fwd, prng=self.prng_fwd1)
                if s1 > 0:
                    fwd_sat_flag = True
                    sat_cnt += 1
            else:
                h0 = z0
                preds = z0

            preds_all.append(preds)

            # 6. Loss + output gradient
            g_out, g_out_sats, loss_val, loss_sat = mse_loss_and_grad_from_targets(
                preds,
                y,
                pred_frac=self.act_frac,
                target_frac=self.act_frac,
                grad_width=self.grad_width,
                grad_frac=self.grad_frac,
                loss_width=self.loss_width,
                loss_frac=self.loss_frac,
                rounding=self.rounding,
                saturation=self.saturation,
                scale_2x=self.scale_2x,
                prng=self.prng_loss,
            )
            losses_all.append(loss_val)
            if loss_sat or any(g_out_sats):
                bwd_sat_flag = True
                sat_cnt += 1

            # 7-9. Backward
            if self.num_layers == 2:
                wg1, gin1, wgs1, gins1 = dense_backward_rtl(
                    g_out,
                    h0,
                    self.w1,
                    act_frac=self.act_frac,
                    weight_frac=self.weight_frac,
                    grad_out_frac=self.grad_frac,
                    grad_in_width=self.grad_width,
                    grad_in_frac=self.grad_frac,
                    weight_grad_width=self.grad_width,
                    weight_grad_frac=self.grad_frac,
                    accum_width=self.acc_width,
                    accum_frac=self.acc_frac_bwd,
                    p_lanes=self.p_lanes,
                    rounding=self.rounding,
                    saturation=self.saturation,
                    prng=self.prng_bwd1,
                )
                if wgs1 or gins1:
                    bwd_sat_flag = True
                    sat_cnt += 1
                g0_pre = relu_grad(gin1, h0)
                wg0, _, wgs0, gins0 = dense_backward_rtl(
                    g0_pre,
                    x,
                    self.w0,
                    act_frac=self.act_frac,
                    weight_frac=self.weight_frac,
                    grad_out_frac=self.grad_frac,
                    grad_in_width=self.grad_width,
                    grad_in_frac=self.grad_frac,
                    weight_grad_width=self.grad_width,
                    weight_grad_frac=self.grad_frac,
                    accum_width=self.acc_width,
                    accum_frac=self.acc_frac_bwd,
                    p_lanes=self.p_lanes,
                    rounding=self.rounding,
                    saturation=self.saturation,
                    prng=self.prng_bwd0,
                )
                if wgs0 or gins0:
                    bwd_sat_flag = True
                    sat_cnt += 1
                grad_abs_max = max([abs(v) for v in g_out] + [abs(v) for v in g0_pre]) & 0xFFFF
            else:
                wg0, _, wgs0, gins0 = dense_backward_rtl(
                    g_out,
                    x,
                    self.w0,
                    act_frac=self.act_frac,
                    weight_frac=self.weight_frac,
                    grad_out_frac=self.grad_frac,
                    grad_in_width=self.grad_width,
                    grad_in_frac=self.grad_frac,
                    weight_grad_width=self.grad_width,
                    weight_grad_frac=self.grad_frac,
                    accum_width=self.acc_width,
                    accum_frac=self.acc_frac_bwd,
                    p_lanes=self.p_lanes,
                    rounding=self.rounding,
                    saturation=self.saturation,
                    prng=self.prng_bwd0,
                )
                if wgs0 or gins0:
                    bwd_sat_flag = True
                    sat_cnt += 1
                g0_pre = g_out
                wg1 = []
                grad_abs_max = max(abs(v) for v in g_out) & 0xFFFF

            # 10-11. Momentum & Weight/Bias updates
            frz0 = self.freeze_cfg or bool(self.freeze_mask & 1)
            frz1 = self.freeze_cfg or bool((self.freeze_mask >> 1) & 1)
            zero_upd = 0
            w_chg = 0

            def _update_elem(
                w_old: int,
                v_old: int,
                g_val: int,
                frz: bool,
            ) -> tuple[int, int, bool, bool]:
                nonlocal zero_upd, w_chg
                sm = False
                sw = False
                if self.use_momentum_cfg:
                    v_new, sm = momentum_step_rtl(
                        v_old,
                        g_val,
                        opt_state_width=self.opt_state_width,
                        opt_state_frac=self.opt_state_frac,
                        grad_frac=self.grad_frac,
                        lr_shift=self.lr_shift,
                        momentum_shift=self.momentum_shift,
                        freeze=frz,
                        rounding=self.rounding,
                        saturation=self.saturation,
                        prng=self.prng_mom,
                    )
                    w_new, sw = momentum_weight_update_rtl(
                        w_old,
                        v_new,
                        weight_width=self.weight_width,
                        weight_frac=self.weight_frac,
                        opt_state_frac=self.opt_state_frac,
                        freeze=frz,
                        rounding=self.rounding,
                        saturation=self.saturation,
                        prng=self.prng_sgd,
                    )
                else:
                    v_new = v_old
                    w_new, sw = sgd_step_rtl(
                        w_old,
                        g_val,
                        weight_width=self.weight_width,
                        weight_frac=self.weight_frac,
                        grad_frac=self.grad_frac,
                        lr_shift=self.lr_shift,
                        freeze=frz,
                        rounding=self.rounding,
                        saturation=self.saturation,
                        prng=self.prng_sgd,
                    )
                if w_new == w_old:
                    zero_upd += 1
                else:
                    w_chg += 1
                return w_new, v_new, sm, sw

            mom_sat_any = False
            opt_sat_any = False
            for o in range(self.out0):
                for i in range(self.in_dim):
                    wn, vn, sm, sw = _update_elem(self.w0[o][i], self.vw0[o][i], wg0[o][i], frz0)
                    self.w0[o][i] = wn
                    self.vw0[o][i] = vn
                    if sm:
                        mom_sat_any = True
                    if sw:
                        opt_sat_any = True
            if self.num_layers == 2:
                for o in range(self.out_dim):
                    for i in range(self.hidden_dim):
                        wn, vn, sm, sw = _update_elem(
                            self.w1[o][i], self.vw1[o][i], wg1[o][i], frz1
                        )
                        self.w1[o][i] = wn
                        self.vw1[o][i] = vn
                        if sm:
                            mom_sat_any = True
                        if sw:
                            opt_sat_any = True
            if self.use_bias:
                for o in range(self.out0):
                    bn, vn, sm, sw = _update_elem(self.b0[o], self.vb0[o], g0_pre[o], frz0)
                    self.b0[o] = bn
                    self.vb0[o] = vn
                    if sm:
                        mom_sat_any = True
                    if sw:
                        opt_sat_any = True
                if self.num_layers == 2:
                    for o in range(self.out_dim):
                        bn, vn, sm, sw = _update_elem(self.b1[o], self.vb1[o], g_out[o], frz1)
                        self.b1[o] = bn
                        self.vb1[o] = vn
                        if sm:
                            mom_sat_any = True
                        if sw:
                            opt_sat_any = True

            if mom_sat_any:
                opt_sat_flag = True
                sat_cnt += 1
            if opt_sat_any:
                opt_sat_flag = True
                sat_cnt += 1

            # 12. Replay write (loss_val, 0 LFSR words)
            if self.replay_en_cfg:
                if self.replay_buf.full:
                    replay_full_flag = True
                else:
                    self.replay_buf.step(
                        wr_valid=True, wr_data=loss_val & ((1 << self.sample_width) - 1)
                    )

            # 13. Precision policy telemetry update
            _, _, fmask_pc, _, _, pc_chg, pc_err = self.precision_ctl.step(
                loss_value=loss_val & 0xFFFF,
                grad_abs_max=grad_abs_max,
                saturation_count=sat_cnt & 0xFFFF,
                zero_update_count=zero_upd & 0xFFFF,
                weight_change_count=w_chg & 0xFFFF,
                task_adapt=self.adapt_en_cfg,
                task_id=self.task_id_cfg,
            )
            if self.adapt_enable:
                self.freeze_mask = fmask_pc
            if pc_chg:
                policy_changed = True
            if pc_err:
                error = True

        return {
            "preds": preds_all,
            "losses": losses_all,
            "fwd_sat_flag": fwd_sat_flag,
            "bwd_sat_flag": bwd_sat_flag,
            "opt_sat_flag": opt_sat_flag,
            "replay_full_flag": replay_full_flag,
            "policy_changed": policy_changed,
            "error": error,
        }
