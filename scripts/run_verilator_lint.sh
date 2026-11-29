#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

verilator --version
for mod in ft_lfsr ft_stoch_round ft_fx_mac ft_relu ft_relu_grad ft_dense_fwd ft_loss_grad ft_dense_bwd ft_pow2_scale ft_sgd_update ft_momentum ft_precision_ctl ft_replay_buf ft_task_gate ft_train_ctrl; do
    echo "Linting rtl/${mod}.v..."
    extra=""
    if [ "${mod}" = "ft_fx_mac" ] || [ "${mod}" = "ft_dense_fwd" ] || [ "${mod}" = "ft_loss_grad" ] || [ "${mod}" = "ft_dense_bwd" ] || [ "${mod}" = "ft_pow2_scale" ]; then
        extra="rtl/ft_stoch_round.v"
    elif [ "${mod}" = "ft_sgd_update" ] || [ "${mod}" = "ft_momentum" ]; then
        extra="rtl/ft_stoch_round.v rtl/ft_pow2_scale.v"
    elif [ "${mod}" = "ft_replay_buf" ]; then
        extra="rtl/ft_lfsr.v"
    fi
    verilator --lint-only -Wall -Wno-DECLFILENAME -Irtl --top-module "${mod}" "rtl/${mod}.v" ${extra}
done
echo "Verilator lint: 0 warnings/errors"
