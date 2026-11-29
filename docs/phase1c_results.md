# FPGATrain Phase 1c Tuning Results

**Final Phase 1c Acceptance Status:** `TARGET MET` *(via pre-registered validation-only confirmation below; initial 6-experiment sweep was `CONDITIONALLY MET`)*
- **Float32 SGD+momentum MSE (10k):** `95.06%`
- **Required fixed-point accuracy (<= 1.00 pp gap):** `94.06%`
- **Final validation-selected & single-test result:** `val_lr-7_ts1_ep10` (**`94.61%` test**, `94.90%` val, **`+0.45 pp` gap**, `sat=43746`, `zero_upd=94.71%`)

## Diagnostic Metric Definitions

- `zero_gradient_fraction`: fraction of gradient elements equal to zero after quantization (`90.83%` without momentum, `91.07%` with `momentum_shift=3`).
- `below_lsb_update_fraction`: fraction of proposed updates whose magnitude is below one weight LSB before stochastic rounding (`96.02%` without momentum, `96.15%` with `momentum_shift=3`).
- `zero_update_rate`: fraction of weight elements whose stored value does not change after quantization, rounding, and saturation (`93.92%` without momentum, `83.88%` with `momentum_shift=3` on the 256-sample trace; `94.71%` on the 10-epoch confirmation run).

## Pre-Registered Validation-Only Confirmation (`scripts/run_phase1c_confirmation.py`)

| Candidate (Val-Only Grid) | LR Shift | Mom Shift | Target Shift | Epochs | Val Acc | Test Acc |
|---|---|---|---|---|---|---|
| `val_lr-8_ts0_ep6` | `-8` | `1` | `0` | 6 | 93.70% | — |
| `val_lr-8_ts0_ep8` | `-8` | `1` | `0` | 8 | 94.70% | — |
| `val_lr-8_ts0_ep10` | `-8` | `1` | `0` | 10 | 94.75% | — |
| `val_lr-8_ts1_ep6` | `-8` | `1` | `1` | 6 | 93.90% | — |
| `val_lr-8_ts1_ep8` | `-8` | `1` | `1` | 8 | 94.50% | — |
| `val_lr-8_ts1_ep10` | `-8` | `1` | `1` | 10 | 94.60% | — |
| `val_lr-7_ts0_ep6` | `-7` | `1` | `0` | 6 | 94.25% | — |
| `val_lr-7_ts0_ep8` | `-7` | `1` | `0` | 8 | 94.45% | — |
| `val_lr-7_ts0_ep10` | `-7` | `1` | `0` | 10 | 94.35% | — |
| `val_lr-7_ts1_ep6` | `-7` | `1` | `1` | 6 | 94.20% | — |
| `val_lr-7_ts1_ep8` | `-7` | `1` | `1` | 8 | 94.75% | — |
| **`val_lr-7_ts1_ep10` (Selected)** | `-7` | `1` | `1` | 10 | **94.90%** | **94.61%** (`TARGET MET`, `+0.45 pp`) |

- Confirmation artifact: [`artifacts/phase1c/phase1c_confirmation.json`](artifacts/phase1c/phase1c_confirmation.json)

## Diagnostics (Zero-Update & Gradient Distribution)

```json
{
  "weight_width": 16,
  "weight_frac": 10,
  "weight_lsb_real": 0.0009765625,
  "grad_width": 18,
  "grad_frac": 12,
  "grad_lsb_real": 0.000244140625,
  "no_momentum": {
    "zero_grad_frac": 0.908302749134131,
    "below_weight_lsb_frac": 0.9602130726542821,
    "step_zero_update_rate": 0.9392034289644331,
    "sat_count": 0,
    "nonzero_quant_grad_count": 74555,
    "nonzero_quant_grad_quantiles_int": {
      "min": 1,
      "p25": 150,
      "p50": 415,
      "p75": 877,
      "p95": 1814,
      "max": 6258
    },
    "nonzero_raw_prod_quantiles_int": {
      "p50": 309824,
      "p95": 1880684,
      "max": 6408200
    }
  },
  "momentum_shift_3": {
    "zero_grad_frac": 0.9107367758186398,
    "below_weight_lsb_frac": 0.9614848177739295,
    "step_zero_update_rate": 0.8387551581843191,
    "sat_count": 0,
    "nonzero_quant_grad_count": 72576,
    "nonzero_quant_grad_quantiles_int": {
      "min": 1,
      "p25": 137,
      "p50": 410,
      "p75": 859,
      "p95": 1821,
      "max": 6982
    },
    "nonzero_raw_prod_quantiles_int": {
      "p50": 289080,
      "p95": 1895280,
      "max": 7149648
    }
  }
}
```

## All Phase 1c Experiments

| Experiment | Name | Epochs | LR Shift | Mom Shift | Target Shift | Val Acc | Test Acc | Gap (pp) | Sat | Zero-Upd | Diverged |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `1_longer_training` | `w16_p1_mom3_lr-7_ep10` | 10 | `-7` | `3` | `0` | 92.80% | 92.92% | +2.14 | 2304325 | 89.77% | `False` |
| `1_longer_training` | `w16_p1_mom3_lr-7_ep20` | 20 | `-7` | `3` | `0` | 93.00% | 92.56% | +2.50 | 6091094 | 89.77% | `False` |
| `1_longer_training` | `w16_p1_mom3_lr-7_ep30` | 30 | `-7` | `3` | `0` | 92.80% | 92.33% | +2.73 | 10194916 | 89.76% | `False` |
| `2_lr_sweep` | `w16_p1_mom3_lr-10` | 10 | `-10` | `3` | `0` | 90.45% | 90.57% | +4.49 | 2071472 | 92.27% | `False` |
| `2_lr_sweep` | `w16_p1_mom3_lr-9` | 10 | `-9` | `3` | `0` | 92.35% | 91.96% | +3.10 | 1979390 | 91.52% | `False` |
| `2_lr_sweep` | `w16_p1_mom3_lr-8` | 10 | `-8` | `3` | `0` | 93.35% | 93.09% | +1.97 | 2094945 | 90.62% | `False` |
| `2_lr_sweep` | `w16_p1_mom3_lr-7` | 10 | `-7` | `3` | `0` | 92.80% | 92.92% | +2.14 | 2304325 | 89.77% | `False` |
| `2_lr_sweep` | `w16_p1_mom3_lr-6` | 10 | `-6` | `3` | `0` | 93.25% | 92.91% | +2.15 | 2756566 | 88.33% | `False` |
| `2_lr_sweep` | `w16_p1_mom3_lr-5` | 10 | `-5` | `3` | `0` | 92.85% | 92.26% | +2.80 | 3219669 | 86.70% | `False` |
| `2_lr_sweep` | `w16_p1_mom3_lr-4` | 10 | `-4` | `3` | `0` | 92.35% | 91.32% | +3.74 | 3762170 | 84.92% | `False` |
| `3_grad_scale` | `w16_gfrac12_lr-8` | 10 | `-8` | `3` | `0` | 93.35% | 93.09% | +1.97 | 2094945 | 90.62% | `False` |
| `3_grad_scale` | `w16_gfrac14_lr-8` | 10 | `-8` | `3` | `0` | 93.15% | 92.64% | +2.42 | 2070185 | 90.66% | `False` |
| `3_grad_scale` | `w16_gfrac16_lr-8` | 10 | `-8` | `3` | `0` | 93.35% | 92.69% | +2.37 | 2094980 | 90.66% | `False` |
| `4_momentum_ablation` | `w16_momNone_lr-8` | 10 | `-8` | `None` | `0` | 88.75% | 88.66% | +6.40 | 0 | 99.34% | `False` |
| `4_momentum_ablation` | `w16_mom1_lr-8` | 10 | `-8` | `1` | `0` | 94.75% | 93.96% | +1.10 | 36970 | 96.65% | `False` |
| `4_momentum_ablation` | `w16_mom2_lr-8` | 10 | `-8` | `2` | `0` | 93.85% | 93.74% | +1.32 | 563232 | 94.44% | `False` |
| `4_momentum_ablation` | `w16_mom3_lr-8` | 10 | `-8` | `3` | `0` | 93.35% | 93.09% | +1.97 | 2094945 | 90.62% | `False` |
| `4_momentum_ablation` | `w16_mom4_lr-8` | 10 | `-8` | `4` | `0` | 90.00% | 89.70% | +5.36 | 3858235 | 84.17% | `False` |
| `5_precision_split` | `w16_gw12_lr-8` | 10 | `-8` | `3` | `0` | 93.10% | 92.52% | +2.54 | 2139318 | 90.69% | `False` |
| `5_precision_split` | `w16_gw14_lr-8` | 10 | `-8` | `3` | `0` | 93.10% | 92.52% | +2.54 | 2139318 | 90.69% | `False` |
| `5_precision_split` | `w16_gw16_lr-8` | 10 | `-8` | `3` | `0` | 93.05% | 92.93% | +2.13 | 2090224 | 90.70% | `False` |
| `5_precision_split` | `w16_gw18_lr-8` | 10 | `-8` | `3` | `0` | 93.35% | 93.09% | +1.97 | 2094945 | 90.62% | `False` |
| `5_precision_split` | `w16_gw20_lr-8` | 10 | `-8` | `3` | `0` | 93.15% | 92.64% | +2.42 | 2070185 | 90.66% | `False` |
| `6_mse_target_scale` | `w16_tshift-1_lr-8` | 10 | `-8` | `3` | `-1` | 87.25% | 87.22% | +7.84 | 3217323 | 90.86% | `False` |
| `6_mse_target_scale` | `w16_tshift0_lr-8` | 10 | `-8` | `3` | `0` | 93.35% | 93.09% | +1.97 | 2094945 | 90.62% | `False` |
| `6_mse_target_scale` | `w16_tshift1_lr-8` | 10 | `-8` | `3` | `1` | 94.15% | 94.38% | +0.68 | 1275544 | 89.49% | `False` |

![Phase 1c LR Sweep](artifacts/phase1c/phase1c_summary.png)
