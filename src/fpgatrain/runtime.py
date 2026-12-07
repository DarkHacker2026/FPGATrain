# SPDX-License-Identifier: Apache-2.0
"""Hardware runtime abstraction with simulator-first Python and Verilator backends."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from fpgatrain.api import MLPConfig
from fpgatrain.quant.stochastic import LfsrPrng
from fpgatrain.reference.activation import relu
from fpgatrain.reference.dense import dense_forward
from fpgatrain.reference.trainer import MlpTrainerRef

_RUNTIME_CPP = r"""// SPDX-License-Identifier: Apache-2.0
// Persistent interactive Verilator runtime worker for ft_mlp_trainer.
#include <cstdint>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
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
#define FT_OUT_DIM 3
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
#ifndef FT_USE_MOMENTUM
#define FT_USE_MOMENTUM 1
#endif
#ifndef FT_ADAPT_ENABLE
#define FT_ADAPT_ENABLE 0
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

int main(int argc, char** argv) {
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

    auto do_reset = [&]() {
        top->rst = 1;
        top->start = 0;
        top->freeze = 0;
        top->task_id = 0;
        top->adapt_en = FT_ADAPT_ENABLE ? 1 : 0;
        top->replay_en = 0;
        top->use_momentum = FT_USE_MOMENTUM ? 1 : 0;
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

        top->cfg_valid = 1;
        for (int i = 0; i < 64 && !top->cfg_ready; ++i) tick();
        tick();
        top->cfg_valid = 0;
        for (int i = 0; i < 32 && !top->cfg_ready; ++i) tick();
    };

    do_reset();

    const int out0 = (FT_NUM_LAYERS == 2) ? FT_HIDDEN_DIM : FT_OUT_DIM;
    const int total_w = (FT_NUM_LAYERS == 2)
        ? (out0 * FT_IN_DIM + FT_OUT_DIM * FT_HIDDEN_DIM)
        : (FT_OUT_DIM * FT_IN_DIM);
    const int total_b = (FT_NUM_LAYERS == 2) ? (out0 + FT_OUT_DIM) : out0;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;

        if (cmd == "QUIT") {
            std::cout << "{\"ok\":true}\n" << std::flush;
            break;
        } else if (cmd == "RESET") {
            do_reset();
            std::cout << "{\"ok\":true}\n" << std::flush;
        } else if (cmd == "LOAD_W") {
            for (int a = 0; a < total_w; ++a) {
                int64_t val = 0;
                iss >> val;
                top->w_wr_en = 1;
                top->w_wr_addr = a;
                top->w_wr_data = mask_u(val, FT_WEIGHT_WIDTH);
                tick();
            }
            top->w_wr_en = 0;
            std::cout << "{\"ok\":true}\n" << std::flush;
        } else if (cmd == "LOAD_B") {
            for (int a = 0; a < total_b; ++a) {
                int64_t val = 0;
                iss >> val;
                if (FT_USE_BIAS) {
                    top->b_wr_en = 1;
                    top->b_wr_addr = a;
                    top->b_wr_data = mask_u(val, FT_WEIGHT_WIDTH);
                    tick();
                }
            }
            top->b_wr_en = 0;
            std::cout << "{\"ok\":true}\n" << std::flush;
        } else if (cmd == "READ_WB") {
            std::cout << "{\"w\":[";
            for (int a = 0; a < total_w; ++a) {
                top->w_rd_en = 1;
                top->w_rd_addr = a;
                tick();
                top->w_rd_en = 0;
                tick();
                if (a > 0) std::cout << ",";
                std::cout << sign_ext(top->w_rd_data, FT_WEIGHT_WIDTH);
            }
            std::cout << "],\"b\":[";
            if (FT_USE_BIAS) {
                for (int a = 0; a < total_b; ++a) {
                    top->b_rd_en = 1;
                    top->b_rd_addr = a;
                    tick();
                    top->b_rd_en = 0;
                    tick();
                    if (a > 0) std::cout << ",";
                    std::cout << sign_ext(top->b_rd_data, FT_WEIGHT_WIDTH);
                }
            }
            std::cout << "]}\n" << std::flush;
        } else if (cmd == "TRAIN") {
            std::vector<int64_t> xs(FT_BATCH_SIZE * FT_IN_DIM, 0);
            std::vector<int64_t> ys(FT_BATCH_SIZE * FT_OUT_DIM, 0);
            for (int i = 0; i < FT_BATCH_SIZE * FT_IN_DIM; ++i) iss >> xs[i];
            for (int i = 0; i < FT_BATCH_SIZE * FT_OUT_DIM; ++i) iss >> ys[i];

            uint64_t cycles = 0;
            top->start = 1;
            tick();
            ++cycles;
            top->start = 0;

            std::vector<std::vector<int64_t>> preds;
            std::vector<int64_t> losses;
            preds.reserve(FT_BATCH_SIZE);
            losses.reserve(FT_BATCH_SIZE);

            for (int b = 0; b < FT_BATCH_SIZE; ++b) {
                for (int i = 0; i < FT_IN_DIM; ++i) {
                    top->x_valid = 1;
                    top->x_data = mask_u(xs[b * FT_IN_DIM + i], FT_ACT_WIDTH);
                    int guard = 0;
                    while (true) {
                        eval_neg();
                        bool ready = (top->x_ready != 0);
                        tick_pos();
                        ++cycles;
                        if (ready) break;
                    const char* env_xr = std::getenv("FT_RUNTIME_XREADY_CYCLES");
                    const int max_xr = env_xr ? std::atoi(env_xr) : 20000;
                    if (++guard > max_xr) return 2;
                    }
                }
                top->x_valid = 0;

                for (int o = 0; o < FT_OUT_DIM; ++o) {
                    top->y_valid = 1;
                    top->y_data = mask_u(ys[b * FT_OUT_DIM + o], FT_ACT_WIDTH);
                    int guard = 0;
                    while (true) {
                        eval_neg();
                        bool ready = (top->y_ready != 0);
                        tick_pos();
                        ++cycles;
                        if (ready) break;
                    const char* env_yr = std::getenv("FT_RUNTIME_YREADY_CYCLES");
                    const int max_yr = env_yr ? std::atoi(env_yr) : 20000;
                    if (++guard > max_yr) return 3;
                    }
                }
                top->y_valid = 0;

                std::vector<int64_t> sample_preds;
                sample_preds.reserve(FT_OUT_DIM);
                int64_t sample_loss = 0;
                bool got_loss = false;
                int guard = 0;
                while (static_cast<int>(sample_preds.size()) < FT_OUT_DIM || !got_loss) {
                    eval_neg();
                    bool pv = (top->pred_valid != 0) && (top->pred_ready != 0);
                    int64_t pd = sign_ext(top->pred_data, FT_ACT_WIDTH);
                    bool lv = (top->loss_valid != 0) && (top->loss_ready != 0);
                    int64_t ld = sign_ext(top->loss_data, FT_LOSS_WIDTH);
                    tick_pos();
                    ++cycles;
                    if (pv) sample_preds.push_back(pd);
                    if (lv) {
                        sample_loss = ld;
                        got_loss = true;
                    }
                    const char* env_mc = std::getenv("FT_RUNTIME_MAX_CYCLES");
                    const int max_cycles = env_mc ? std::atoi(env_mc) : 50000;
                    if (++guard > max_cycles) return 4;
                }
                preds.push_back(std::move(sample_preds));
                losses.push_back(sample_loss);
            }

            bool err_any = false, fwd_sat = false, bwd_sat = false;
            bool opt_sat = false, rep_full = false, pol_chg = false;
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
                ++cycles;
                if (is_done) break;
                const char* env_dn = std::getenv("FT_RUNTIME_DONE_CYCLES");
                const int max_dn = env_dn ? std::atoi(env_dn) : 20000;
                if (++guard > max_dn) return 5;
            }

            std::cout << "{\"cycles\":" << cycles << ",\"preds\":[";
            for (size_t s = 0; s < preds.size(); ++s) {
                if (s > 0) std::cout << ",";
                std::cout << "[";
                for (size_t j = 0; j < preds[s].size(); ++j) {
                    if (j > 0) std::cout << ",";
                    std::cout << preds[s][j];
                }
                std::cout << "]";
            }
            std::cout << "],\"losses_q\":[";
            for (size_t s = 0; s < losses.size(); ++s) {
                if (s > 0) std::cout << ",";
                std::cout << losses[s];
            }
            std::cout << "],\"flags\":{"
                      << "\"fwd_sat_flag\":" << (fwd_sat ? "true" : "false") << ","
                      << "\"bwd_sat_flag\":" << (bwd_sat ? "true" : "false") << ","
                      << "\"opt_sat_flag\":" << (opt_sat ? "true" : "false") << ","
                      << "\"replay_full_flag\":" << (rep_full ? "true" : "false") << ","
                      << "\"policy_changed\":" << (pol_chg ? "true" : "false") << ","
                      << "\"error\":" << (err_any ? "true" : "false")
                      << "}}\n" << std::flush;
        }
    }

    top->final();
    return 0;
}
"""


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


def _ensure_runtime_binary(cfg: MLPConfig, build_root: Path | None = None) -> Path:
    if not shutil.which("verilator"):
        raise RuntimeError("Verilator executable 'verilator' not found on PATH.")
    b_root = build_root or (_repo_root() / "sim_build" / "runtime")
    key_raw = json.dumps(cfg.to_dict(), sort_keys=True).encode("utf-8")
    bkey = hashlib.sha256(key_raw).hexdigest()[:12]
    bdir = b_root / f"rt_{bkey}"
    bdir.mkdir(parents=True, exist_ok=True)

    cpp_path = bdir / "runtime_main.cpp"
    cpp_changed = not cpp_path.exists() or cpp_path.read_text(encoding="utf-8") != _RUNTIME_CPP
    if cpp_changed:
        cpp_path.write_text(_RUNTIME_CPP, encoding="utf-8")

    rtl_files = _rtl_sources()
    bin_path = bdir / "Vft_mlp_trainer"
    rtl_newer = False
    if bin_path.exists():
        bm = bin_path.stat().st_mtime
        rtl_newer = any(s.stat().st_mtime > bm for s in rtl_files)

    if bin_path.exists() and not cpp_changed and not rtl_newer:
        return bin_path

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
            f"-DFT_USE_MOMENTUM={int(cfg.use_momentum)}",
            f"-DFT_ADAPT_ENABLE={int(cfg.adapt_enable)}",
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

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Verilator runtime build failed:\n{proc.stdout}\n{proc.stderr}")
    return bin_path


class Runtime(ABC):
    """Abstract hardware/simulator execution runtime for FPGATrain."""

    config: MLPConfig
    backend: str

    @abstractmethod
    def load_weights(self, weights: dict[str, Any] | list[int]) -> None:
        """Load weights into the runtime."""

    @abstractmethod
    def load_biases(self, biases: dict[str, Any] | list[int]) -> None:
        """Load biases into the runtime."""

    @abstractmethod
    def train(
        self,
        x: list[int] | list[list[int]],
        y: list[int] | list[list[int]],
    ) -> dict[str, Any]:
        """Execute one training pass and return predictions, losses, flags, and backend info."""

    @abstractmethod
    def predict(self, x: list[int] | list[list[int]]) -> list[int] | list[list[int]]:
        """Run forward inference without mutating weights or optimizer state."""

    @abstractmethod
    def reset(self) -> None:
        """Reset weights, biases, LFSRs, and controller state."""

    @abstractmethod
    def close(self) -> None:
        """Release runtime resources."""

    def __enter__(self) -> Runtime:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class SimulatedRuntime(Runtime):
    """Simulator-first runtime supporting ``'python'`` (default) and ``'verilator'``."""

    def __init__(
        self,
        config: MLPConfig | dict[str, Any] | None = None,
        *,
        backend: str = "python",
        build_root: Path | str | None = None,
    ) -> None:
        if config is None:
            cfg = MLPConfig()
        elif isinstance(config, dict):
            cfg = MLPConfig.from_dict(config)
        else:
            cfg = config
        cfg.validate()

        if backend == "fpga":
            raise NotImplementedError(
                "Hardware FPGA backend is not implemented in v0.1; "
                "use backend='python' or backend='verilator'."
            )
        if backend not in ("python", "verilator"):
            raise ValueError(f"Unsupported backend {backend!r}; expected 'python' or 'verilator'")

        self.config = cfg
        self.backend = backend
        self._closed = False
        self._proc: subprocess.Popen[str] | None = None
        self._ref = MlpTrainerRef(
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
        self._ref.configure(
            freeze=False,
            task_id=0,
            adapt_en=cfg.adapt_enable,
            replay_en=False,
            use_momentum=cfg.use_momentum,
        )

        if backend == "verilator":
            b_root = Path(build_root) if build_root is not None else None
            bin_path = _ensure_runtime_binary(cfg, build_root=b_root)
            self._proc = subprocess.Popen(
                [str(bin_path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("SimulatedRuntime is closed.")

    def _send_cmd(self, cmd_line: str) -> dict[str, Any]:
        assert self._proc is not None
        assert self._proc.stdin is not None
        assert self._proc.stdout is not None
        self._proc.stdin.write(cmd_line + "\n")
        self._proc.stdin.flush()
        resp_line = self._proc.stdout.readline()
        if not resp_line:
            err_msg = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Verilator runtime process exited unexpectedly: {err_msg}")
        res: dict[str, Any] = json.loads(resp_line)
        return res

    def _flatten_weights(self, weights: dict[str, Any] | list[int]) -> list[int]:
        if isinstance(weights, list):
            if len(weights) != self._ref.total_weights:
                raise ValueError(
                    f"Expected {self._ref.total_weights} weights, got {len(weights)}"
                )
            return [int(v) for v in weights]
        flat: list[int] = []
        for row in weights.get("w0", []):
            flat.extend(int(v) for v in row)
        if self.config.num_layers == 2:
            for row in weights.get("w1", []):
                flat.extend(int(v) for v in row)
        if len(flat) != self._ref.total_weights:
            raise ValueError(f"Expected {self._ref.total_weights} weights, got {len(flat)}")
        return flat

    def _flatten_biases(self, biases: dict[str, Any] | list[int]) -> list[int]:
        if isinstance(biases, list):
            if len(biases) != self._ref.total_biases:
                raise ValueError(f"Expected {self._ref.total_biases} biases, got {len(biases)}")
            return [int(v) for v in biases]
        flat = [int(v) for v in biases.get("b0", [])]
        if self.config.num_layers == 2:
            flat.extend(int(v) for v in biases.get("b1", []))
        if len(flat) != self._ref.total_biases:
            raise ValueError(f"Expected {self._ref.total_biases} biases, got {len(flat)}")
        return flat

    def load_weights(self, weights: dict[str, Any] | list[int]) -> None:
        self._check_open()
        flat = self._flatten_weights(weights)
        for addr, val in enumerate(flat):
            self._ref.write_weight(addr, val)
        if self.backend == "verilator":
            payload = " ".join(str(v) for v in flat)
            self._send_cmd(f"LOAD_W {payload}")

    def load_biases(self, biases: dict[str, Any] | list[int]) -> None:
        self._check_open()
        flat = self._flatten_biases(biases)
        for addr, val in enumerate(flat):
            self._ref.write_bias(addr, val)
        if self.backend == "verilator":
            payload = " ".join(str(v) for v in flat)
            self._send_cmd(f"LOAD_B {payload}")

    def _normalize_batch(
        self,
        x: list[int] | list[list[int]],
        y: list[int] | list[list[int]],
    ) -> list[tuple[list[int], list[int]]]:
        if x and isinstance(x[0], int):
            if self.config.batch_size != 1:
                raise ValueError(
                    f"Single-sample x/y passed but batch_size={self.config.batch_size}"
                )
            bx = [[int(v) for v in x]]  # type: ignore[arg-type]
            by = [[int(v) for v in y]]  # type: ignore[arg-type]
        else:
            bx = [[int(v) for v in row] for row in x]  # type: ignore[union-attr]
            by = [[int(v) for v in row] for row in y]  # type: ignore[union-attr]
        if len(bx) != self.config.batch_size or len(by) != self.config.batch_size:
            raise ValueError(
                f"Expected batch_size={self.config.batch_size} samples, got {len(bx)}/{len(by)}"
            )
        return list(zip(bx, by, strict=True))

    def train(
        self,
        x: list[int] | list[list[int]],
        y: list[int] | list[list[int]],
    ) -> dict[str, Any]:
        self._check_open()
        batch = self._normalize_batch(x, y)

        if self.backend == "python":
            res = self._ref.run_pass(batch)
            return {
                "backend": "python",
                "predictions": res["preds"],
                "losses": [float(lv) / (1 << self.config.loss_frac) for lv in res["losses"]],
                "losses_q": res["losses"],
                "flags": {
                    "fwd_sat_flag": res["fwd_sat_flag"],
                    "bwd_sat_flag": res["bwd_sat_flag"],
                    "opt_sat_flag": res["opt_sat_flag"],
                    "replay_full_flag": res["replay_full_flag"],
                    "policy_changed": res["policy_changed"],
                    "error": res["error"],
                },
                "weights": {
                    "w0": [r[:] for r in self._ref.w0],
                    "w1": [r[:] for r in self._ref.w1] if self.config.num_layers == 2 else [],
                },
                "biases": {
                    "b0": list(self._ref.b0) if self.config.use_bias else [],
                    "b1": (
                        list(self._ref.b1)
                        if (self.config.use_bias and self.config.num_layers == 2)
                        else []
                    ),
                },
                "cycles": None,
            }

        xs_flat = " ".join(str(v) for xv, _ in batch for v in xv)
        ys_flat = " ".join(str(v) for _, yv in batch for v in yv)
        sim_res = self._send_cmd(f"TRAIN {xs_flat} {ys_flat}")
        wb = self._send_cmd("READ_WB")

        w_flat: list[int] = wb["w"]
        b_flat: list[int] = wb["b"]
        w0_sz = self._ref.out0 * self.config.in_dim
        w0 = [
            w_flat[o * self.config.in_dim : (o + 1) * self.config.in_dim]
            for o in range(self._ref.out0)
        ]
        w1 = (
            [
                w_flat[
                    w0_sz + o * self.config.hidden_dim : w0_sz + (o + 1) * self.config.hidden_dim
                ]
                for o in range(self.config.out_dim)
            ]
            if self.config.num_layers == 2
            else []
        )
        b0 = b_flat[: self._ref.out0] if self.config.use_bias else []
        b1 = (
            b_flat[self._ref.out0 :]
            if (self.config.use_bias and self.config.num_layers == 2)
            else []
        )
        # Keep mirror reference weights synced for non-mutating predict()
        for addr, val in enumerate(w_flat):
            self._ref.write_weight(addr, val)
        if self.config.use_bias:
            for addr, val in enumerate(b_flat):
                self._ref.write_bias(addr, val)

        losses_q = [int(v) for v in sim_res["losses_q"]]
        return {
            "backend": "verilator",
            "predictions": sim_res["preds"],
            "losses": [float(lv) / (1 << self.config.loss_frac) for lv in losses_q],
            "losses_q": losses_q,
            "flags": sim_res["flags"],
            "weights": {"w0": w0, "w1": w1},
            "biases": {"b0": b0, "b1": b1},
            "cycles": int(sim_res["cycles"]),
        }

    def predict(self, x: list[int] | list[list[int]]) -> list[int] | list[list[int]]:
        self._check_open()
        single = bool(x and isinstance(x[0], int))
        inputs: list[list[int]] = (
            [[int(v) for v in x]]  # type: ignore[arg-type]
            if single
            else [[int(v) for v in row] for row in x]  # type: ignore[union-attr]
        )

        cfg_fwd = self._ref._fwd_cfg()
        prng0 = LfsrPrng(self.config.lfsr_width, self._ref.prng_fwd0.state)
        prng1 = LfsrPrng(self.config.lfsr_width, self._ref.prng_fwd1.state)

        preds: list[list[int]] = []
        for xv in inputs:
            b0_in = self._ref.b0 if self._ref.use_bias else None
            z0, _ = dense_forward(xv, self._ref.w0, b0_in, cfg_fwd, prng=prng0)
            if self.config.num_layers == 2:
                h0 = relu(z0)
                b1_in = self._ref.b1 if self._ref.use_bias else None
                out, _ = dense_forward(h0, self._ref.w1, b1_in, cfg_fwd, prng=prng1)
            else:
                out = z0
            preds.append(out)
        return preds[0] if single else preds

    def reset(self) -> None:
        self._check_open()
        self._ref.reset()
        self._ref.configure(
            freeze=False,
            task_id=0,
            adapt_en=self.config.adapt_enable,
            replay_en=False,
            use_momentum=self.config.use_momentum,
        )
        if self.backend == "verilator":
            self._send_cmd("RESET")

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._proc is not None:
                try:
                    self._send_cmd("QUIT")
                except Exception:
                    pass
                self._proc.wait(timeout=5)
                self._proc = None


__all__ = ["Runtime", "SimulatedRuntime"]
