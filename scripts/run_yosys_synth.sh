#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

# Free open-source synthesis flow using Yosys (no FPGA board required).
# Outputs are strictly labeled:
#   "SYNTHESIZED (Yosys), not place-and-route, not board-measured"
# No Fmax or power numbers are invented.

TARGET="${1:-xilinx}"
OUT_DIR="${2:-docs/artifacts/phase3}"
mkdir -p "${OUT_DIR}" /tmp/yosys_logs

if ! command -v yosys >/dev/null 2>&1; then
    echo "ERROR: yosys not found on PATH. Install yosys (e.g. apt install yosys or OSS CAD Suite)." >&2
    exit 1
fi

RTL_SRCS="rtl/ft_lfsr.v rtl/ft_stoch_round.v rtl/ft_dense_fwd.v rtl/ft_relu.v rtl/ft_loss_grad.v rtl/ft_dense_bwd.v rtl/ft_relu_grad.v rtl/ft_pow2_scale.v rtl/ft_momentum.v rtl/ft_sgd_update.v rtl/ft_precision_ctl.v rtl/ft_replay_buf.v rtl/ft_task_gate.v rtl/ft_train_ctrl.v rtl/ft_mlp_trainer.v"

run_case() {
    local name="$1"
    local num_layers="$2"
    local p_lanes="$3"
    local log="/tmp/yosys_logs/${name}_${TARGET}.log"
    echo "Synthesizing ${name} (NUM_LAYERS=${num_layers}, P=${p_lanes}, target=${TARGET})..."
    yosys -q -l "${log}" -p "
        read_verilog -Irtl ${RTL_SRCS};
        chparam -set NUM_LAYERS ${num_layers} -set IN_DIM 4 -set HIDDEN_DIM 4 -set OUT_DIM 4 -set P ${p_lanes} -set BATCH_SIZE 1 ft_mlp_trainer;
        synth_${TARGET} -top ft_mlp_trainer;
        stat
    "
}

run_case "L1_B1_P1" 1 1
run_case "L2_B1_P1" 2 1
run_case "L2_B1_P4" 2 4

python3 scripts/parse_yosys_stats.py \
    --target "${TARGET}" \
    --logs /tmp/yosys_logs/L1_B1_P1_${TARGET}.log /tmp/yosys_logs/L2_B1_P1_${TARGET}.log /tmp/yosys_logs/L2_B1_P4_${TARGET}.log \
    --output-json "${OUT_DIR}/yosys_synth.json" \
    --output-md "${OUT_DIR}/yosys_synth.md"
