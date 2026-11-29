# SPDX-License-Identifier: Apache-2.0
"""Bit-exact Python reference models for ft_precision_ctl, ft_replay_buf, and ft_task_gate."""

from __future__ import annotations

from dataclasses import dataclass, field

from fpgatrain.quant.stochastic import LfsrPrng


@dataclass
class PrecisionControllerRef:
    """Bit-exact reference for ``rtl/ft_precision_ctl.v``."""

    num_layers: int = 2
    adapt_enable: bool = True
    base_lr_shift: int = 7
    lr_shift_min: int = 4
    lr_shift_max: int = 10
    base_round_mode: int = 1
    sat_high_threshold: int = 64
    zero_high_threshold: int = 512
    loss_patience: int = 3
    hysteresis_cooldown: int = 2

    lr_shift: int = field(init=False)
    rounding_mode: int = field(init=False)
    freeze_mask: int = field(init=False, default=0)
    precision_profile: int = field(init=False, default=0)
    replay_enable: bool = field(init=False, default=False)
    loss_inc_cnt: int = field(init=False, default=0)
    cooldown_cnt: int = field(init=False, default=0)
    prev_loss: int = field(init=False, default=0xFFFF)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.lr_shift = self.base_lr_shift
        self.rounding_mode = self.base_round_mode & 1
        self.freeze_mask = 0
        self.precision_profile = 0
        self.replay_enable = False
        self.loss_inc_cnt = 0
        self.cooldown_cnt = 0
        self.prev_loss = 0xFFFF

    def step(
        self,
        *,
        loss_value: int,
        grad_abs_max: int,
        saturation_count: int,
        zero_update_count: int,
        weight_change_count: int,
        task_adapt: bool,
        task_id: int,
    ) -> tuple[int, int, int, int, bool, bool, bool]:
        """Advance one accepted telemetry sample.

        Returns ``(lr_shift, rounding_mode, freeze_mask, precision_profile,
        replay_enable, policy_changed, error)``.
        """
        err = (grad_abs_max & 0xFFFF) == 0xFFFF
        loss_u = loss_value & 0xFFFF
        next_loss_inc = (
            min(self.loss_patience, self.loss_inc_cnt + 1)
            if loss_u > self.prev_loss
            else 0
        )
        self.loss_inc_cnt = next_loss_inc
        self.prev_loss = loss_u

        if not self.adapt_enable:
            return (
                self.lr_shift,
                self.rounding_mode,
                self.freeze_mask,
                self.precision_profile,
                self.replay_enable,
                False,
                err,
            )

        new_prof = self.precision_profile
        new_rep = self.replay_enable
        new_freeze = self.freeze_mask
        if task_adapt:
            tid = task_id & 0x3
            new_prof = tid
            new_rep = tid != 0
            mask_all = (1 << self.num_layers) - 1
            new_freeze = (1 & mask_all) if tid >= 2 else 0

        new_lr = self.lr_shift
        if self.cooldown_cnt == 0:
            if (saturation_count & 0xFFFF) > self.sat_high_threshold or (
                next_loss_inc >= self.loss_patience
            ):
                new_lr = min(self.lr_shift_max, self.lr_shift + 1)
                self.cooldown_cnt = self.hysteresis_cooldown
            elif (zero_update_count & 0xFFFF) > self.zero_high_threshold and (
                (weight_change_count & 0xFFFF) < (zero_update_count & 0xFFFF)
            ):
                new_lr = max(self.lr_shift_min, self.lr_shift - 1)
                self.cooldown_cnt = self.hysteresis_cooldown
        else:
            self.cooldown_cnt -= 1

        changed = (
            new_lr != self.lr_shift
            or new_freeze != self.freeze_mask
            or new_prof != self.precision_profile
            or new_rep != self.replay_enable
        )
        self.lr_shift = new_lr
        self.freeze_mask = new_freeze
        self.precision_profile = new_prof
        self.replay_enable = new_rep
        return (
            self.lr_shift,
            self.rounding_mode,
            self.freeze_mask,
            self.precision_profile,
            self.replay_enable,
            changed,
            err,
        )


@dataclass
class ReplayBufferRef:
    """Bit-exact reference for ``rtl/ft_replay_buf.v`` (read-first collision semantics)."""

    depth: int = 16
    sample_width: int = 16
    lfsr_width: int = 16
    seed: int = 0xA5A5

    mem: list[int] = field(init=False)
    head_ptr: int = field(init=False, default=0)
    wr_ptr: int = field(init=False, default=0)
    count: int = field(init=False, default=0)
    prng: LfsrPrng = field(init=False)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.mem = [0] * self.depth
        self.head_ptr = 0
        self.wr_ptr = 0
        self.count = 0
        self.prng = LfsrPrng(width=self.lfsr_width, seed=self.seed)

    @property
    def full(self) -> bool:
        return self.count == self.depth

    @property
    def empty(self) -> bool:
        return self.count == 0

    def step(
        self,
        *,
        wr_valid: bool = False,
        wr_data: int = 0,
        rd_req_valid: bool = False,
        rd_addr: int = 0,
        rd_rand: bool = False,
        clear: bool = False,
    ) -> tuple[bool, int, int, bool, bool]:
        """Execute one cycle of replay buffer operations.

        Returns ``(rd_valid, rd_data, count, full, empty)``.
        """
        if clear:
            self.head_ptr = 0
            self.wr_ptr = 0
            self.count = 0
            return False, 0, self.count, self.full, self.empty

        rd_valid = False
        rd_data = 0
        # Read-first semantics: read uses pre-write memory and pre-write head_ptr/count
        if rd_req_valid and self.count > 0:
            if rd_rand:
                lfsr_word = self.prng.next_word()
                offset = (lfsr_word * self.count) >> self.lfsr_width
            else:
                offset = rd_addr % self.depth
            read_idx = (self.head_ptr + offset) % self.depth
            rd_data = self.mem[read_idx]
            rd_valid = True

        if wr_valid:
            mask = (1 << self.sample_width) - 1
            self.mem[self.wr_ptr] = wr_data & mask
            self.wr_ptr = (self.wr_ptr + 1) % self.depth
            if self.count == self.depth:
                self.head_ptr = (self.head_ptr + 1) % self.depth
            else:
                self.count += 1

        return rd_valid, rd_data, self.count, self.full, self.empty


@dataclass
class TaskGateRef:
    """Bit-exact reference for ``rtl/ft_task_gate.v``."""

    num_layers: int = 2
    base_lr_shift: int = 7
    lr_shift_min: int = 4
    lr_shift_max: int = 10

    freeze_mask: int = field(init=False, default=0)
    lr_shift: int = field(init=False)
    replay_enable: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.freeze_mask = 0
        self.lr_shift = self.base_lr_shift
        self.replay_enable = False

    def step(
        self,
        *,
        task_id: int,
        adapt_en: bool,
        lr_offset: int,
        freeze_mask_in: int,
        replay_en_in: bool,
    ) -> tuple[int, int, bool, bool]:
        """Compute policy for one accepted configuration.

        Returns ``(freeze_mask, lr_shift, replay_enable, policy_changed)``.
        """
        mask_all = (1 << self.num_layers) - 1
        if not adapt_en:
            cand_freeze = 0
            cand_lr = self.base_lr_shift
            cand_replay = False
        else:
            tid = task_id & 0x3
            prof_freeze = (1 & mask_all) if tid >= 2 else 0
            prof_replay = tid != 0
            cand_freeze = (freeze_mask_in & mask_all) | prof_freeze
            cand_replay = bool(replay_en_in) or prof_replay
            cand_lr = max(self.lr_shift_min, min(self.lr_shift_max, self.base_lr_shift + lr_offset))

        changed = (cand_freeze, cand_lr, cand_replay) != (
            self.freeze_mask,
            self.lr_shift,
            self.replay_enable,
        )
        self.freeze_mask = cand_freeze
        self.lr_shift = cand_lr
        self.replay_enable = cand_replay
        return self.freeze_mask, self.lr_shift, self.replay_enable, changed
