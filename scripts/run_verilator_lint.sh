#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

verilator --version
for mod in ft_lfsr ft_stoch_round ft_fx_mac ft_relu ft_relu_grad ft_dense_fwd ft_loss_grad ft_dense_bwd; do
    echo "Linting rtl/${mod}.v..."
    extra=""
    if [ "${mod}" = "ft_fx_mac" ] || [ "${mod}" = "ft_dense_fwd" ] || [ "${mod}" = "ft_loss_grad" ] || [ "${mod}" = "ft_dense_bwd" ]; then
        extra="rtl/ft_stoch_round.v"
    fi
    verilator --lint-only -Wall -Wno-DECLFILENAME -Irtl --top-module "${mod}" "rtl/${mod}.v" ${extra}
done
echo "Verilator lint: 0 warnings/errors"
