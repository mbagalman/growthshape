# Irregular input design notes (`irregular="tolerate"`)

Internal reference for detector thresholds used by
[`src/growthshape/_irregular.py`](../../src/growthshape/_irregular.py).

## Defaults

| Knob | Value | Role |
| --- | --- | --- |
| `max_decline_fraction` | 0.35 | Sum of downward moves / observed range |
| `max_single_dip` | 0.25 | Worst single relative dip |
| Step jump score | 6.0 | Log-diff jump + rate-change (MAD units) |
| Prefer-step vs seasonal | score ≥ 12.0 when both fire | Avoid stacking transforms |
| Seasonal score | 0.28 | Periodogram peak / non-DC power |
| Seasonal dominance | 1.8× runner-up | Suppress broadband noise peaks |
| Min seasonal period | 2 | And need ≥ 2 full cycles to deseasonalize |
| Fragility cap under tolerate | 0.30 | Effective `max_weight_ci_width` |

## Conflict policy

1. Prefer last-regime / `regime_shift` when the Chow break is decisive.
2. Else deseasonalize / `seasonal_structure` when seasonal energy is strong.
3. Else soft-monotone mild-noise fit, or `excessive_irregularity`.

Never apply cumulative-max in this path.
