// SPDX-License-Identifier: Apache-2.0
// Minimal Verilator C++ harness for FuseSoC `sim` target on ft_mlp_trainer.
#include <cstdint>
#include <iostream>
#include <memory>

#include "Vft_mlp_trainer.h"
#include "verilated.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto top = std::make_unique<Vft_mlp_trainer>();

    auto tick = [&]() {
        top->clk = 0;
        top->eval();
        top->clk = 1;
        top->eval();
    };

    // Initialize inputs and hold synchronous reset.
    top->rst = 1;
    top->start = 0;
    top->freeze = 0;
    top->task_id = 0;
    top->adapt_en = 0;
    top->replay_en = 0;
    top->use_momentum = 1;
    top->cfg_valid = 0;
    top->x_valid = 0;
    top->x_data = 0;
    top->y_valid = 0;
    top->y_data = 0;
    top->pred_ready = 1;
    top->loss_ready = 1;
    top->w_wr_en = 0;
    top->w_wr_addr = 0;
    top->w_wr_data = 0;
    top->w_rd_en = 0;
    top->w_rd_addr = 0;
    top->b_wr_en = 0;
    top->b_wr_addr = 0;
    top->b_wr_data = 0;
    top->b_rd_en = 0;
    top->b_rd_addr = 0;
    top->rep_rd_req_valid = 0;
    top->rep_rd_addr = 0;
    top->rep_rd_rand = 0;
    top->rep_rd_ready = 1;

    for (int i = 0; i < 3; ++i) {
        tick();
    }
    top->rst = 0;
    tick();

    // Commit default runtime policy.
    top->cfg_valid = 1;
    for (int i = 0; i < 64 && !top->cfg_ready; ++i) {
        tick();
    }
    tick();
    top->cfg_valid = 0;
    for (int i = 0; i < 16 && !top->cfg_ready; ++i) {
        tick();
    }

    // Start one training pass.
    top->start = 1;
    tick();
    top->start = 0;

    uint64_t cycles = 1;
    int preds_seen = 0;
    int losses_seen = 0;
    const uint64_t max_cycles = 50000;

    while (!top->done && cycles < max_cycles) {
        top->x_valid = top->x_ready ? 1 : 0;
        top->x_data = static_cast<uint32_t>((cycles * 17) & 0xFF);
        top->y_valid = top->y_ready ? 1 : 0;
        top->y_data = static_cast<uint32_t>((cycles * 23) & 0x7F);
        tick();
        ++cycles;
        if (top->pred_valid && top->pred_ready) {
            ++preds_seen;
        }
        if (top->loss_valid && top->loss_ready) {
            ++losses_seen;
        }
    }

    if (!top->done) {
        std::cerr << "ERROR: Timeout waiting for ft_mlp_trainer done after "
                  << cycles << " cycles\n";
        return 1;
    }
    if (top->error) {
        std::cerr << "ERROR: ft_mlp_trainer asserted error flag\n";
        return 1;
    }

    std::cout << "FUSESOC_SIM_PASS cycles=" << cycles
              << " preds=" << preds_seen
              << " losses=" << losses_seen << "\n";
    top->final();
    return 0;
}
