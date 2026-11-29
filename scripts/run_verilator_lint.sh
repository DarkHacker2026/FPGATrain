#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

verilator --version
for mod in ft_lfsr ft_stoch_round ft_fx_mac; do
    echo "Linting rtl/${mod}.v..."
    verilator --lint-only -Wall -Wno-DECLFILENAME -Irtl --top-module "${mod}" "rtl/${mod}.v" \
        $( [ "${mod}" = "ft_fx_mac" ] && echo "rtl/ft_stoch_round.v" || true )
done
echo "Verilator lint: 0 warnings/errors"
