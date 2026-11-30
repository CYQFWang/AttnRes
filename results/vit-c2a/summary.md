# vit-c2a

| variant | seeds | val acc | val loss | test acc | clean-train acc | growth ratio (input) |
|---|---|---|---|---|---|---|
| baseline | [0, 1, 2] | 63.12 [61.67, 64.57] | 1.5736 | 63.40 | 96.85 | 1.84 [1.63, 2.04] |
| block-S4 | [0, 1, 2] | 61.32 [60.16, 62.48] | 1.6652 | 61.62 | 97.49 | 1.53 [1.05, 2.01] |

| variant vs baseline | Δ val acc (pp, paired 95% CI) | Δ val loss | verdict (acc) | growth lower in all seeds |
|---|---|---|---|---|
| block-S4 (seeds [0, 1, 2]) | -1.80 [-4.40, +0.80] | +0.0916 [-0.0173, +0.2006] | inconclusive | True |
