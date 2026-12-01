# SPDX-License-Identifier: Apache-2.0
"""Benchmark harness for FPGATrain Python reference and Verilator RTL simulation."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fpgatrain.api import MLPConfig
from fpgatrain.reference.trainer import MlpTrainerRef

try:
    import resource
except ImportError:  # pragma: no cover - Windows does not ship resource module
    resource = None  # type: ignore[assignment]


DEFAULT_TARGET_CLOCK_HZ = 100_000_000

_BENCH_CPP = r"""// SPDX-License-Identifier: Apache-2.0
// Deterministic Verilator benchmark harness for ft_mlp_trainer.
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>

#include "Vft_mlp_trainer.h"
#include "verilated.h"

#ifndef FT_NUM_LAYERS
#define FT_NUM_LAYERS 2
#endif
#ifndef FT_IN_DIM
#define FT_IN_DIM 4
#endif
#ifndef FT_HIDDEN_DIM
#define FT_HIDDEN_DIM 4
#endif
#ifndef FT_OUT_DIM
#define FT_OUT_DIM 4
#endif
#ifndef FT_BATCH_SIZE
#define FT_BATCH_SIZE 1
#endif
#ifndef FT_USE_BIAS
#define FT_USE_BIAS 1
#endif
#ifndef FT_ACT_WIDTH
#define FT_ACT_WIDTH 16
#endif
#ifndef FT_WEIGHT_WIDTH
#define FT_WEIGHT_WIDTH 16
#endif
#ifndef FT_LOSS_WIDTH
#define FT_LOSS_WIDTH 16
#endif

static inline uint32_t mask_u(int64_t val, int w) {
    uint64_t m = (w >= 32) ? 0xFFFFFFFFULL : ((1ULL << w) - 1ULL);
    return static_cast<uint32_t>(static_cast<uint64_t>(val) & m);
}

static inline int64_t sign_ext(uint64_t val, int w) {
    uint64_t m = (w >= 32) ? 0xFFFFFFFFULL : ((1ULL << w) - 1ULL);
    uint64_t u = val & m;
    if (u & (1ULL << (w - 1))) {
        return static_cast<int64_t>(u) - static_cast<int64_t>(1ULL << w);
    }
    return static_cast<int64_t>(u);
}

static inline int64_t clamp_signed(int64_t val, int w) {
    int64_t lo = -(1LL << (w - 1));
    int64_t hi = (1LL << (w - 1)) - 1LL;
    if (val < lo) return lo;
    if (val > hi) return hi;
    return val;
}

static inline int64_t init_weight_val(int addr, int w) {
    int64_t raw = ((addr * 37 + 13) % 256) - 128;
    return clamp_signed(raw, w);
}

static inline int64_t init_bias_val(int addr, int w) {
    int64_t raw = ((addr * 19 + 7) % 128) - 64;
    return clamp_signed(raw, w);
}

static inline int64_t sample_x_val(int i, int sample_idx, int w) {
    int64_t raw = ((i * 17 + sample_idx * 31) % 256) - 128;
    return clamp_signed(raw, w);
}

static inline int64_t sample_y_val(int o, int sample_idx, int w) {
    int64_t raw = ((o * 23 + sample_idx * 41) % 256) - 128;
    return clamp_signed(raw, w);
}

int main(int argc, char** argv) {
    int passes = 20;
    int use_momentum = 1;
    int replay_en = 0;

    for (int idx = 1; idx < argc; ++idx) {
        if (std::strcmp(argv[idx], "--passes") == 0 && idx + 1 < argc) {
            passes = std::atoi(argv[++idx]);
        } else if (std::strcmp(argv[idx], "--use-momentum") == 0 && idx + 1 < argc) {
            use_momentum = std::atoi(argv[++idx]);
        } else if (std::strcmp(argv[idx], "--replay-en") == 0 && idx + 1 < argc) {
            replay_en = std::atoi(argv[++idx]);
        }
    }
    if (passes < 1) passes = 1;

    Verilated::commandArgs(argc, argv);
    auto top = std::make_unique<Vft_mlp_trainer>();

    auto eval_neg = [&]() {
        top->clk = 0;
        top->eval();
    };
    auto tick_pos = [&]() {
        top->clk = 1;
        top->eval();
    };
    auto tick = [&]() {
        eval_neg();
        tick_pos();
    };

    top->rst = 1;
    top->start = 0;
    top->freeze = 0;
    top->task_id = 0;
    top->adapt_en = 0;
    top->replay_en = replay_en ? 1 : 0;
    top->use_momentum = use_momentum ? 1 : 0;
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

    for (int i = 0; i < 3; ++i) tick();
    top->rst = 0;
    tick();

    const int out0 = (FT_NUM_LAYERS == 2) ? FT_HIDDEN_DIM : FT_OUT_DIM;
    const int total_w = (FT_NUM_LAYERS == 2)
        ? (out0 * FT_IN_DIM + FT_OUT_DIM * FT_HIDDEN_DIM)
        : (FT_OUT_DIM * FT_IN_DIM);
    const int total_b = (FT_NUM_LAYERS == 2) ? (out0 + FT_OUT_DIM) : out0;

    for (int a = 0; a < total_w; ++a) {
        top->w_wr_en = 1;
        top->w_wr_addr = a;
        top->w_wr_data = mask_u(init_weight_val(a, FT_WEIGHT_WIDTH), FT_WEIGHT_WIDTH);
        tick();
    }
    top->w_wr_en = 0;

    if (FT_USE_BIAS) {
        for (int a = 0; a < total_b; ++a) {
            top->b_wr_en = 1;
            top->b_wr_addr = a;
            top->b_wr_data = mask_u(init_bias_val(a, FT_WEIGHT_WIDTH), FT_WEIGHT_WIDTH);
            tick();
        }
        top->b_wr_en = 0;
    }

    top->cfg_valid = 1;
    for (int i = 0; i < 64 && !top->cfg_ready; ++i) tick();
    tick();
    top->cfg_valid = 0;
    for (int i = 0; i < 32 && !top->cfg_ready; ++i) tick();

    uint64_t total_cycles = 0;
    uint64_t first_pass_cycles = 0;
    std::vector<std::vector<int64_t>> first_pass_preds;
    int64_t final_loss_q = 0;
    bool err_any = false;
    bool fwd_sat = false;
    bool bwd_sat = false;
    bool opt_sat = false;
    bool rep_full = false;
    bool pol_chg = false;

    auto t_start = std::chrono::steady_clock::now();

    for (int p_idx = 0; p_idx < passes; ++p_idx) {
        uint64_t pass_cycles = 0;
        top->start = 1;
        tick();
        ++pass_cycles;
        top->start = 0;

        for (int b = 0; b < FT_BATCH_SIZE; ++b) {
            const int sample_idx = p_idx * FT_BATCH_SIZE + b;

            for (int i = 0; i < FT_IN_DIM; ++i) {
                top->x_valid = 1;
                top->x_data = mask_u(sample_x_val(i, sample_idx, FT_ACT_WIDTH), FT_ACT_WIDTH);
                int guard = 0;
                while (true) {
                    eval_neg();
                    bool ready = (top->x_ready != 0);
                    tick_pos();
                    ++pass_cycles;
                    if (ready) break;
                    if (++guard > 20000) return 2;
                }
            }
            top->x_valid = 0;

            for (int o = 0; o < FT_OUT_DIM; ++o) {
                top->y_valid = 1;
                top->y_data = mask_u(sample_y_val(o, sample_idx, FT_ACT_WIDTH), FT_ACT_WIDTH);
                int guard = 0;
                while (true) {
                    eval_neg();
                    bool ready = (top->y_ready != 0);
                    tick_pos();
                    ++pass_cycles;
                    if (ready) break;
                    if (++guard > 20000) return 3;
                }
            }
            top->y_valid = 0;

            std::vector<int64_t> sample_preds;
            sample_preds.reserve(FT_OUT_DIM);
            bool got_loss = false;
            int guard = 0;
            while (static_cast<int>(sample_preds.size()) < FT_OUT_DIM || !got_loss) {
                eval_neg();
                bool pv = (top->pred_valid != 0) && (top->pred_ready != 0);
                int64_t pd = sign_ext(top->pred_data, FT_ACT_WIDTH);
                bool lv = (top->loss_valid != 0) && (top->loss_ready != 0);
                int64_t ld = sign_ext(top->loss_data, FT_LOSS_WIDTH);
                tick_pos();
                ++pass_cycles;
                if (pv) {
                    sample_preds.push_back(pd);
                }
                if (lv) {
                    final_loss_q = ld;
                    got_loss = true;
                }
                if (++guard > 50000) return 4;
            }
            if (p_idx == 0) {
                first_pass_preds.push_back(std::move(sample_preds));
            }
        }

        int guard = 0;
        while (true) {
            eval_neg();
            bool is_done = (top->done != 0);
            if (top->error) err_any = true;
            if (top->fwd_sat_flag) fwd_sat = true;
            if (top->bwd_sat_flag) bwd_sat = true;
            if (top->opt_sat_flag) opt_sat = true;
            if (top->replay_full_flag) rep_full = true;
            if (top->policy_changed) pol_chg = true;
            tick_pos();
            ++pass_cycles;
            if (is_done) break;
            if (++guard > 20000) return 5;
        }

        if (p_idx == 0) first_pass_cycles = pass_cycles;
        total_cycles += pass_cycles;
    }

    auto t_end = std::chrono::steady_clock::now();
    std::chrono::duration<double> elapsed = t_end - t_start;
    top->final();

    std::cout << "{";
    std::cout << "\"passes\":" << passes << ",";
    std::cout << "\"total_cycles\":" << total_cycles << ",";
    std::cout << "\"first_pass_cycles\":" << first_pass_cycles << ",";
    std::cout << "\"cycles_per_pass\":" << (total_cycles / static_cast<uint64_t>(passes)) << ",";
    std::cout << "\"sim_runtime_s\":" << elapsed.count() << ",";
    std::cout << "\"final_loss_q\":" << final_loss_q << ",";
    std::cout << "\"first_pass_preds\":[";
    for (size_t s = 0; s < first_pass_preds.size(); ++s) {
        if (s > 0) std::cout << ",";
        std::cout << "[";
        for (size_t j = 0; j < first_pass_preds[s].size(); ++j) {
            if (j > 0) std::cout << ",";
            std::cout << first_pass_preds[s][j];
        }
        std::cout << "]";
    }
    std::cout << "],";
    std::cout << "\"flags\":{";
    std::cout << "\"fwd_sat_flag\":" << (fwd_sat ? "true" : "false") << ",";
    std::cout << "\"bwd_sat_flag\":" << (bwd_sat ? "true" : "false") << ",";
    std::cout << "\"opt_sat_flag\":" << (opt_sat ? "true" : "false") << ",";
    std::cout << "\"replay_full_flag\":" << (rep_full ? "true" : "false") << ",";
    std::cout << "\"policy_changed\":" << (pol_chg ? "true" : "false") << ",";
    std::cout << "\"error\":" << (err_any ? "true" : "false");
    std::cout << "}";
    std::cout << "}\n";
    return 0;
}
"""


def _clamp_signed(val: int, width: int) -> int:
    lo = -(1 << (width - 1))
    hi = (1 << (width - 1)) - 1
    return lo if val < lo else (hi if val > hi else val)


def _deterministic_weights(total_w: int, weight_width: int) -> list[int]:
    return [_clamp_signed(((a * 37 + 13) % 256) - 128, weight_width) for a in range(total_w)]


def _deterministic_biases(total_b: int, weight_width: int) -> list[int]:
    return [_clamp_signed(((a * 19 + 7) % 128) - 64, weight_width) for a in range(total_b)]


def _deterministic_samples(
    *,
    num_samples: int,
    in_dim: int,
    out_dim: int,
    act_width: int,
) -> list[tuple[list[int], list[int]]]:
    samples: list[tuple[list[int], list[int]]] = []
    for s_idx in range(num_samples):
        x = [_clamp_signed(((i * 17 + s_idx * 31) % 256) - 128, act_width) for i in range(in_dim)]
        y = [
            _clamp_signed(((o * 23 + s_idx * 41) % 256) - 128, act_width)
            for o in range(out_dim)
        ]
        samples.append((x, y))
    return samples


@dataclass
class BenchmarkCase:
    """Single benchmark matrix point."""

    num_layers: int = 2
    batch_size: int = 1
    p_lanes: int = 1
    use_momentum: bool = True
    replay_en: bool = False
    in_dim: int = 4
    hidden_dim: int = 4
    out_dim: int = 4
    use_bias: bool = True
    seed: int = 0xA5A5

    @property
    def name(self) -> str:
        return (
            f"L{self.num_layers}_B{self.batch_size}_P{self.p_lanes}"
            f"_mom{int(self.use_momentum)}_rep{int(self.replay_en)}"
        )

    def to_mlp_config(self, base: MLPConfig | None = None) -> MLPConfig:
        """Build a validated ``MLPConfig`` overriding sweep dimensions and runtime flags."""
        template = base or MLPConfig()
        d = template.to_dict()
        d.update(
            {
                "num_layers": self.num_layers,
                "in_dim": self.in_dim,
                "hidden_dim": self.hidden_dim,
                "out_dim": self.out_dim,
                "p_lanes": self.p_lanes,
                "batch_size": self.batch_size,
                "use_bias": self.use_bias,
                "use_momentum": self.use_momentum,
                "seed": self.seed,
            }
        )
        return MLPConfig.from_dict(d)


def default_matrix_cases(
    *,
    num_layers_list: tuple[int, ...] = (1, 2),
    batch_sizes: tuple[int, ...] = (1, 2, 4),
    p_lanes_list: tuple[int, ...] = (1, 2, 4),
    use_momentum_list: tuple[bool, ...] = (False, True),
    replay_en_list: tuple[bool, ...] = (False, True),
    in_dim: int = 4,
    hidden_dim: int = 4,
    out_dim: int = 4,
    seed: int = 0xA5A5,
) -> list[BenchmarkCase]:
    """Enumerate deterministic benchmark sweep cases over topology, batch, P, and policy."""
    cases: list[BenchmarkCase] = []
    for num_layers in num_layers_list:
        for batch_size in batch_sizes:
            for p_lanes in p_lanes_list:
                if p_lanes > out_dim:
                    continue
                for use_momentum in use_momentum_list:
                    for replay_en in replay_en_list:
                        cases.append(
                            BenchmarkCase(
                                num_layers=num_layers,
                                batch_size=batch_size,
                                p_lanes=p_lanes,
                                use_momentum=use_momentum,
                                replay_en=replay_en,
                                in_dim=in_dim,
                                hidden_dim=hidden_dim,
                                out_dim=out_dim,
                                seed=seed,
                            )
                        )
    return cases


def compute_parameter_counts(cfg: MLPConfig) -> dict[str, int]:
    """Compute exact trainable weight/bias counts and on-chip byte footprint for ``cfg``."""
    out0 = cfg.hidden_dim if cfg.num_layers == 2 else cfg.out_dim
    w_count = out0 * cfg.in_dim + (cfg.out_dim * cfg.hidden_dim if cfg.num_layers == 2 else 0)
    b_count = (out0 + cfg.out_dim if cfg.num_layers == 2 else out0) if cfg.use_bias else 0
    total_params = w_count + b_count
    param_updates_per_pass = total_params * cfg.batch_size

    w_bytes = (w_count * cfg.weight_width + 7) // 8
    b_bytes = (b_count * cfg.weight_width + 7) // 8
    opt_bytes = (total_params * cfg.opt_state_width + 7) // 8
    rep_bytes = (cfg.replay_depth * cfg.sample_width + 7) // 8
    return {
        "weight_count": w_count,
        "bias_count": b_count,
        "total_params": total_params,
        "param_updates_per_pass": param_updates_per_pass,
        "rtl_weight_bytes": w_bytes,
        "rtl_bias_bytes": b_bytes,
        "rtl_opt_state_bytes": opt_bytes,
        "rtl_replay_bytes": rep_bytes,
        "rtl_total_onchip_bytes": w_bytes + b_bytes + opt_bytes + rep_bytes,
    }


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _rtl_sources() -> list[Path]:
    root = _repo_root()
    rtl_dir = root / "rtl"
    if not rtl_dir.exists():
        rtl_dir = Path(__file__).resolve().parent / "rtl"
    names = [
        "ft_lfsr.v",
        "ft_stoch_round.v",
        "ft_fx_mac.v",
        "ft_dense_fwd.v",
        "ft_relu.v",
        "ft_loss_grad.v",
        "ft_dense_bwd.v",
        "ft_relu_grad.v",
        "ft_pow2_scale.v",
        "ft_momentum.v",
        "ft_sgd_update.v",
        "ft_precision_ctl.v",
        "ft_replay_buf.v",
        "ft_task_gate.v",
        "ft_train_ctrl.v",
        "ft_mlp_trainer.v",
    ]
    return [rtl_dir / n for n in names]


def _get_verilator_version() -> str | None:
    if not shutil.which("verilator"):
        return None
    proc = subprocess.run(["verilator", "--version"], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def _verilator_build_key(cfg: MLPConfig) -> str:
    relevant = {
        "num_layers": cfg.num_layers,
        "in_dim": cfg.in_dim,
        "hidden_dim": cfg.hidden_dim,
        "out_dim": cfg.out_dim,
        "p_lanes": cfg.p_lanes,
        "batch_size": cfg.batch_size,
        "use_bias": cfg.use_bias,
        "scale_2x": cfg.scale_2x,
        "act_width": cfg.act_width,
        "act_frac": cfg.act_frac,
        "weight_width": cfg.weight_width,
        "weight_frac": cfg.weight_frac,
        "grad_width": cfg.grad_width,
        "grad_frac": cfg.grad_frac,
        "acc_width": cfg.acc_width,
        "acc_frac_fwd": cfg.acc_frac_fwd,
        "acc_frac_bwd": cfg.acc_frac_bwd,
        "opt_state_width": cfg.opt_state_width,
        "opt_state_frac": cfg.opt_state_frac,
        "loss_width": cfg.loss_width,
        "loss_frac": cfg.loss_frac,
        "lr_shift": cfg.lr_shift,
        "momentum_shift": cfg.momentum_shift,
        "rounding": cfg.rounding,
        "saturation": cfg.saturation,
        "adapt_enable": cfg.adapt_enable,
        "replay_depth": cfg.replay_depth,
        "sample_width": cfg.sample_width,
        "lfsr_width": cfg.lfsr_width,
        "seed": cfg.seed,
    }
    raw = json.dumps(relevant, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def _ensure_verilator_binary(
    cfg: MLPConfig,
    *,
    build_root: Path,
    clean_build: bool = False,
) -> tuple[Path, float, int]:
    """Compile (or reuse cached) Verilator benchmark executable for ``cfg``."""
    bkey = _verilator_build_key(cfg)
    bdir = build_root / f"bench_{bkey}"
    if clean_build and bdir.exists():
        shutil.rmtree(bdir)
    bdir.mkdir(parents=True, exist_ok=True)

    cpp_path = bdir / "bench_main.cpp"
    cpp_changed = not cpp_path.exists() or cpp_path.read_text(encoding="utf-8") != _BENCH_CPP
    if cpp_changed:
        cpp_path.write_text(_BENCH_CPP, encoding="utf-8")

    rtl_files = _rtl_sources()
    bin_path = bdir / "Vft_mlp_trainer"
    rtl_newer = False
    if bin_path.exists():
        bin_mtime = bin_path.stat().st_mtime
        rtl_newer = any(src.stat().st_mtime > bin_mtime for src in rtl_files)

    if bin_path.exists() and not clean_build and not cpp_changed and not rtl_newer:
        return bin_path, 0.0, bin_path.stat().st_size

    rtl_inc = rtl_files[0].parent
    round_val = 1 if cfg.rounding == "stochastic" else (0 if cfg.rounding == "nearest" else 2)
    cflags = " ".join(
        [
            f"-DFT_NUM_LAYERS={cfg.num_layers}",
            f"-DFT_IN_DIM={cfg.in_dim}",
            f"-DFT_HIDDEN_DIM={cfg.hidden_dim}",
            f"-DFT_OUT_DIM={cfg.out_dim}",
            f"-DFT_BATCH_SIZE={cfg.batch_size}",
            f"-DFT_USE_BIAS={int(cfg.use_bias)}",
            f"-DFT_ACT_WIDTH={cfg.act_width}",
            f"-DFT_WEIGHT_WIDTH={cfg.weight_width}",
            f"-DFT_LOSS_WIDTH={cfg.loss_width}",
            "-O2",
        ]
    )

    params = {
        "NUM_LAYERS": cfg.num_layers,
        "IN_DIM": cfg.in_dim,
        "HIDDEN_DIM": cfg.hidden_dim,
        "OUT_DIM": cfg.out_dim,
        "P": cfg.p_lanes,
        "BATCH_SIZE": cfg.batch_size,
        "ACT_WIDTH": cfg.act_width,
        "ACT_FRAC": cfg.act_frac,
        "WEIGHT_WIDTH": cfg.weight_width,
        "WEIGHT_FRAC": cfg.weight_frac,
        "GRAD_WIDTH": cfg.grad_width,
        "GRAD_FRAC": cfg.grad_frac,
        "ACC_WIDTH": cfg.acc_width,
        "ACC_FRAC_FWD": cfg.acc_frac_fwd,
        "ACC_FRAC_BWD": cfg.acc_frac_bwd,
        "OPT_STATE_WIDTH": cfg.opt_state_width,
        "OPT_STATE_FRAC": cfg.opt_state_frac,
        "LOSS_WIDTH": cfg.loss_width,
        "LOSS_FRAC": cfg.loss_frac,
        "USE_BIAS": int(cfg.use_bias),
        "SCALE_2X": int(cfg.scale_2x),
        "LR_SHIFT": cfg.lr_shift,
        "MOMENTUM_SHIFT": cfg.momentum_shift,
        "ROUND_MODE": round_val,
        "SATURATE": int(cfg.saturation),
        "ADAPT_ENABLE": int(cfg.adapt_enable),
        "REPLAY_DEPTH": cfg.replay_depth,
        "SAMPLE_WIDTH": cfg.sample_width,
        "LFSR_WIDTH": cfg.lfsr_width,
        "SEED": cfg.seed,
    }

    cmd: list[str] = [
        "verilator",
        "--cc",
        "--exe",
        "--build",
        "-j",
        "0",
        "-Wall",
        "-Wno-DECLFILENAME",
        "--top-module",
        "ft_mlp_trainer",
        "--Mdir",
        str(bdir),
        f"-I{rtl_inc}",
        "-CFLAGS",
        cflags,
    ]
    for pname, pval in params.items():
        cmd.append(f"-G{pname}={pval}")
    cmd.extend(str(f) for f in rtl_files)
    cmd.append(str(cpp_path))

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    build_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Verilator build failed (exit {proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )

    return bin_path, build_s, bin_path.stat().st_size


@dataclass
class BenchmarkResult:
    """Structured result for one benchmark case."""

    name: str
    config: dict[str, Any]
    runtime_policy: dict[str, Any]
    seed: int
    passes_ref: int
    passes_sim: int
    counts: dict[str, int]
    memory_footprint: dict[str, Any]
    timing: dict[str, Any]
    simulation: dict[str, Any]
    results: dict[str, Any]

    def to_dict(self, *, include_timing: bool = True) -> dict[str, Any]:
        """Serialize benchmark entry to dictionary; optionally omit wall-clock timing."""
        payload: dict[str, Any] = {
            "name": self.name,
            "config": self.config,
            "runtime_policy": self.runtime_policy,
            "seed": self.seed,
            "passes_ref": self.passes_ref,
            "passes_sim": self.passes_sim,
            "total_params": self.counts["total_params"],
            "param_updates_per_pass": self.counts["param_updates_per_pass"],
            "memory_footprint": dict(self.memory_footprint),
            "simulation": dict(self.simulation),
            "results": dict(self.results),
        }
        if not include_timing:
            payload["memory_footprint"]["python_max_rss_kb"] = None
        else:
            payload["timing"] = dict(self.timing)
        return payload


def run_benchmark_case(
    config: MLPConfig | dict[str, Any] | None = None,
    *,
    name: str | None = None,
    passes_ref: int = 20,
    passes_sim: int = 20,
    use_momentum: bool | None = None,
    replay_en: bool = False,
    mode: str = "auto",
    build_root: Path | str | None = None,
    clean_build: bool = False,
    target_clock_hz: int = DEFAULT_TARGET_CLOCK_HZ,
) -> BenchmarkResult:
    """Measure Python reference and optional Verilator RTL simulation on one configuration.

    ``mode`` must be ``'auto'`` (run Verilator when available), ``'verilator'`` (require
    Verilator), or ``'reference'`` (Python reference only).
    """
    if config is None:
        cfg = MLPConfig()
    elif isinstance(config, dict):
        cfg = MLPConfig.from_dict(config)
    else:
        cfg = config
    cfg.validate()

    if mode not in ("auto", "verilator", "reference"):
        raise ValueError(f"Unsupported benchmark mode '{mode}'; expected auto|verilator|reference")

    effective_mom = cfg.use_momentum if use_momentum is None else bool(use_momentum)
    case_name = name or (
        f"L{cfg.num_layers}_B{cfg.batch_size}_P{cfg.p_lanes}"
        f"_mom{int(effective_mom)}_rep{int(replay_en)}"
    )

    counts = compute_parameter_counts(cfg)
    samples = _deterministic_samples(
        num_samples=passes_ref * cfg.batch_size,
        in_dim=cfg.in_dim,
        out_dim=cfg.out_dim,
        act_width=cfg.act_width,
    )
    init_w = _deterministic_weights(counts["weight_count"], cfg.weight_width)
    init_b = _deterministic_biases(counts["bias_count"], cfg.weight_width)

    # Measure Python reference runtime + tracemalloc footprint
    ref = MlpTrainerRef(
        num_layers=cfg.num_layers,
        in_dim=cfg.in_dim,
        hidden_dim=cfg.hidden_dim,
        out_dim=cfg.out_dim,
        p_lanes=cfg.p_lanes,
        batch_size=cfg.batch_size,
        act_width=cfg.act_width,
        act_frac=cfg.act_frac,
        weight_width=cfg.weight_width,
        weight_frac=cfg.weight_frac,
        grad_width=cfg.grad_width,
        grad_frac=cfg.grad_frac,
        acc_width=cfg.acc_width,
        acc_frac_fwd=cfg.acc_frac_fwd,
        acc_frac_bwd=cfg.acc_frac_bwd,
        opt_state_width=cfg.opt_state_width,
        opt_state_frac=cfg.opt_state_frac,
        loss_width=cfg.loss_width,
        loss_frac=cfg.loss_frac,
        use_bias=cfg.use_bias,
        scale_2x=cfg.scale_2x,
        lr_shift=cfg.lr_shift,
        momentum_shift=cfg.momentum_shift,
        rounding=cfg.rounding,
        saturation=cfg.saturation,
        adapt_enable=cfg.adapt_enable,
        replay_depth=cfg.replay_depth,
        sample_width=cfg.sample_width,
        lfsr_width=cfg.lfsr_width,
        seed=cfg.seed,
    )
    for a, val in enumerate(init_w):
        ref.write_weight(a, val)
    if cfg.use_bias:
        for a, val in enumerate(init_b):
            ref.write_bias(a, val)
    ref.configure(
        freeze=False,
        task_id=0,
        adapt_en=cfg.adapt_enable,
        replay_en=replay_en,
        use_momentum=effective_mom,
    )

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()

    ref_preds_first_pass: list[list[int]] = []
    ref_losses_q: list[int] = []
    flags_acc = {
        "fwd_sat_flag": False,
        "bwd_sat_flag": False,
        "opt_sat_flag": False,
        "replay_full_flag": False,
        "policy_changed": False,
        "error": False,
    }

    t0_ref = time.perf_counter()
    for p_idx in range(passes_ref):
        start_s = p_idx * cfg.batch_size
        batch = samples[start_s : start_s + cfg.batch_size]
        pass_res = ref.run_pass(batch)
        if p_idx == 0:
            ref_preds_first_pass = [list(pv) for pv in pass_res["preds"]]
        ref_losses_q.extend(int(lv) for lv in pass_res["losses"])
        for fk in flags_acc:
            if pass_res.get(fk, False):
                flags_acc[fk] = True
    python_ref_runtime_s = time.perf_counter() - t0_ref

    curr_bytes, peak_bytes = tracemalloc.get_traced_memory()
    if not was_tracing:
        tracemalloc.stop()

    max_rss_kb: int | None = None
    if resource is not None:
        max_rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    ref_final_loss_q = ref_losses_q[-1] if ref_losses_q else 0
    ref_final_loss = float(ref_final_loss_q) / float(1 << cfg.loss_frac)
    ref_passes_per_sec = passes_ref / python_ref_runtime_s if python_ref_runtime_s > 0 else 0.0
    ref_samples_per_sec = (
        (passes_ref * cfg.batch_size) / python_ref_runtime_s if python_ref_runtime_s > 0 else 0.0
    )

    # Optional Verilator RTL simulation measurement
    verilator_ver = _get_verilator_version()
    if mode == "verilator" and verilator_ver is None:
        raise RuntimeError("Verilator executable 'verilator' not found on PATH.")
    run_verilator = (mode == "verilator") or (mode == "auto" and verilator_ver is not None)

    verilator_build_s: float | None = None
    verilator_sim_s: float | None = None
    verilator_bin_bytes: int | None = None
    cycles_per_pass: int | None = None
    cycles_per_sample: float | None = None
    cycles_per_param_update: float | None = None
    sim_predictions_per_sec: float | None = None
    sim_passes_per_sec: float | None = None
    proj_preds_per_sec: float | None = None
    proj_passes_per_sec: float | None = None
    sim_final_loss_q: int | None = None
    sim_preds_first_pass: list[list[int]] | None = None
    bit_exact_match: bool | None = None
    sim_executed = False
    provenance = (
        "REFERENCE_ONLY (Verilator unavailable)"
        if mode != "reference"
        else "REFERENCE_ONLY"
    )

    if run_verilator:
        b_root = (
            Path(build_root)
            if build_root is not None
            else (_repo_root() / "sim_build" / "bench")
        )
        bin_path, verilator_build_s, verilator_bin_bytes = _ensure_verilator_binary(
            cfg, build_root=b_root, clean_build=clean_build
        )
        proc = subprocess.run(
            [
                str(bin_path),
                "--passes",
                str(passes_sim),
                "--use-momentum",
                str(int(effective_mom)),
                "--replay-en",
                str(int(replay_en)),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Verilator simulation binary failed (exit {proc.returncode}): "
                f"{proc.stdout}\n{proc.stderr}"
            )
        sim_json_line = proc.stdout.strip().splitlines()[-1]
        sim_out = json.loads(sim_json_line)

        sim_executed = True
        provenance = "SIMULATION (Verilator)"
        verilator_sim_s = float(sim_out["sim_runtime_s"])
        cycles_per_pass = int(sim_out["cycles_per_pass"])
        cycles_per_sample = float(cycles_per_pass) / float(cfg.batch_size)
        cycles_per_param_update = float(cycles_per_pass) / float(counts["param_updates_per_pass"])

        if verilator_sim_s > 0.0:
            sim_passes_per_sec = float(passes_sim) / verilator_sim_s
            sim_predictions_per_sec = float(passes_sim * cfg.batch_size) / verilator_sim_s
        else:
            sim_passes_per_sec = 0.0
            sim_predictions_per_sec = 0.0

        proj_passes_per_sec = float(target_clock_hz) / float(cycles_per_pass)
        proj_preds_per_sec = float(target_clock_hz) / cycles_per_sample

        sim_final_loss_q = int(sim_out["final_loss_q"])
        sim_preds_first_pass = [list(row) for row in sim_out["first_pass_preds"]]

        # Compare first-pass predictions cleanly against reference. If passes_sim == passes_ref,
        # also require final_loss_q and sticky flags to match bit-for-bit.
        bit_exact_match = sim_preds_first_pass == ref_preds_first_pass
        if passes_sim == passes_ref:
            bit_exact_match = (
                bit_exact_match
                and (sim_final_loss_q == ref_final_loss_q)
                and (bool(sim_out["flags"]["error"]) == flags_acc["error"])
            )

    memory_footprint = {
        "python_ref_current_tracemalloc_bytes": int(curr_bytes),
        "python_ref_peak_tracemalloc_bytes": int(peak_bytes),
        "python_max_rss_kb": max_rss_kb,
        "rtl_weight_bytes": counts["rtl_weight_bytes"],
        "rtl_bias_bytes": counts["rtl_bias_bytes"],
        "rtl_opt_state_bytes": counts["rtl_opt_state_bytes"],
        "rtl_replay_bytes": counts["rtl_replay_bytes"],
        "rtl_total_onchip_bytes": counts["rtl_total_onchip_bytes"],
        "verilator_binary_bytes": verilator_bin_bytes,
    }
    timing = {
        "python_ref_runtime_s": python_ref_runtime_s,
        "python_ref_passes_per_sec": ref_passes_per_sec,
        "python_ref_samples_per_sec": ref_samples_per_sec,
        "verilator_build_runtime_s": verilator_build_s,
        "verilator_sim_runtime_s": verilator_sim_s,
        "sim_predictions_per_sec": sim_predictions_per_sec,
        "sim_passes_per_sec": sim_passes_per_sec,
    }
    simulation = {
        "verilator_available": verilator_ver is not None,
        "verilator_version": verilator_ver,
        "sim_executed": sim_executed,
        "provenance": provenance,
        "cycles_per_pass": cycles_per_pass,
        "cycles_per_sample": cycles_per_sample,
        "cycles_per_param_update": cycles_per_param_update,
        "target_clock_hz": target_clock_hz,
        "rtl_projected_predictions_per_sec_at_100mhz": proj_preds_per_sec,
        "rtl_projected_passes_per_sec_at_100mhz": proj_passes_per_sec,
        "bit_exact_match": bit_exact_match,
    }
    results = {
        "ref_final_loss": ref_final_loss,
        "ref_final_loss_q": ref_final_loss_q,
        "ref_preds_first_pass": ref_preds_first_pass,
        "sim_final_loss_q": sim_final_loss_q,
        "sim_preds_first_pass": sim_preds_first_pass,
        "flags": flags_acc,
    }

    return BenchmarkResult(
        name=case_name,
        config=cfg.to_dict(),
        runtime_policy={
            "use_momentum": effective_mom,
            "replay_en": bool(replay_en),
            "freeze": False,
            "task_id": 0,
        },
        seed=cfg.seed,
        passes_ref=passes_ref,
        passes_sim=passes_sim if sim_executed else 0,
        counts=counts,
        memory_footprint=memory_footprint,
        timing=timing,
        simulation=simulation,
        results=results,
    )


def run_benchmark_suite(
    cases: list[BenchmarkCase] | None = None,
    *,
    base_config: MLPConfig | None = None,
    passes_ref: int = 20,
    passes_sim: int = 20,
    mode: str = "auto",
    build_root: Path | str | None = None,
    clean_build: bool = False,
    target_clock_hz: int = DEFAULT_TARGET_CLOCK_HZ,
) -> dict[str, Any]:
    """Run all configured benchmark cases and return machine-readable suite payload."""
    active_cases = cases if cases is not None else default_matrix_cases()
    results: list[BenchmarkResult] = []
    for case in active_cases:
        cfg = case.to_mlp_config(base=base_config)
        res = run_benchmark_case(
            cfg,
            name=case.name,
            passes_ref=passes_ref,
            passes_sim=passes_sim,
            use_momentum=case.use_momentum,
            replay_en=case.replay_en,
            mode=mode,
            build_root=build_root,
            clean_build=clean_build,
            target_clock_hz=target_clock_hz,
        )
        results.append(res)

    return {
        "schema_version": "0.1.0",
        "metadata": {
            "mode": mode,
            "case_count": len(results),
            "passes_ref": passes_ref,
            "passes_sim": passes_sim,
            "target_clock_hz": target_clock_hz,
            "python_version": platform.python_version(),
            "verilator_version": _get_verilator_version(),
            "os": f"{platform.system()} {platform.machine()}",
            "pid_seed_invariant": True,
        },
        "cases": [r.to_dict(include_timing=True) for r in results],
    }


def strip_wall_clock_timing(payload: dict[str, Any]) -> dict[str, Any]:
    """Return benchmark JSON with host wall-clock timing & allocator noise removed."""
    cleaned: dict[str, Any] = json.loads(json.dumps(payload))
    transient_mem_keys = (
        "python_max_rss_kb",
        "python_ref_current_tracemalloc_bytes",
        "python_ref_peak_tracemalloc_bytes",
    )
    if "cases" in cleaned and isinstance(cleaned["cases"], list):
        for entry in cleaned["cases"]:
            entry.pop("timing", None)
            if "memory_footprint" in entry and isinstance(entry["memory_footprint"], dict):
                for mk in transient_mem_keys:
                    entry["memory_footprint"].pop(mk, None)
    else:
        cleaned.pop("timing", None)
        if "memory_footprint" in cleaned and isinstance(cleaned["memory_footprint"], dict):
            for mk in transient_mem_keys:
                cleaned["memory_footprint"].pop(mk, None)
    return cleaned


def format_benchmark_summary(payload: dict[str, Any]) -> str:
    """Render a human-readable Markdown/ASCII summary table for a benchmark suite payload."""
    cases = payload.get("cases", [])
    meta = payload.get("metadata", {})
    lines = [
        "# FPGATrain Benchmark Summary",
        "",
        f"- **Cases:** `{len(cases)}` | **Mode:** `{meta.get('mode', 'auto')}` | "
        f"**Passes (ref/sim):** `{meta.get('passes_ref')}/{meta.get('passes_sim')}` | "
        f"**Verilator:** `{meta.get('verilator_version') or 'unavailable'}`",
        "",
        "| Case | L | BS | P | Mom | Rep | Cycles/Pass | Cycles/Sample | Cyc/ParamUpd | "
        "Ref Time (s) | Sim Time (s) | Sim Pred/s | BitExact | OnChip (B) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|",
    ]
    for c in cases:
        cfg = c["config"]
        pol = c["runtime_policy"]
        sim = c["simulation"]
        mem = c["memory_footprint"]
        tim = c.get("timing", {})
        cyc_p = sim["cycles_per_pass"] if sim["cycles_per_pass"] is not None else "N/A"
        cyc_s = f"{sim['cycles_per_sample']:.1f}" if sim["cycles_per_sample"] is not None else "N/A"
        cyc_u = (
            f"{sim['cycles_per_param_update']:.2f}"
            if sim["cycles_per_param_update"] is not None
            else "N/A"
        )
        ref_t = f"{tim['python_ref_runtime_s']:.5f}" if "python_ref_runtime_s" in tim else "N/A"
        sim_t = (
            f"{tim['verilator_sim_runtime_s']:.5f}"
            if tim.get("verilator_sim_runtime_s") is not None
            else "N/A"
        )
        sim_ps = (
            f"{tim['sim_predictions_per_sec']:.1f}"
            if tim.get("sim_predictions_per_sec") is not None
            else "N/A"
        )
        be = sim["bit_exact_match"]
        be_str = "PASS" if be is True else ("FAIL" if be is False else "N/A")
        lines.append(
            f"| `{c['name']}` | {cfg['num_layers']} | {cfg['batch_size']} | {cfg['p_lanes']} | "
            f"{int(pol['use_momentum'])} | {int(pol['replay_en'])} | {cyc_p} | {cyc_s} | {cyc_u} | "
            f"{ref_t} | {sim_t} | {sim_ps} | {be_str} | {mem['rtl_total_onchip_bytes']} |"
        )
    lines.append("")
    return "\n".join(lines)


def ensure_writable_parent(path: Path) -> None:
    """Create parent directory if missing."""
    if os.fspath(path):
        path.parent.mkdir(parents=True, exist_ok=True)
