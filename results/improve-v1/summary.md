# improve-v1

| variant | seeds | val loss (mean [95% CI]) | val ppl | growth ratio (input) | growth ratio (output) | min/run |
|---|---|---|---|---|---|---|
| baseline | [0, 1, 2, 3] | 3.4269 [3.4144, 3.4395] | 30.78 | 2.92 [2.82, 3.02] | 4.49 [2.55, 6.43] | 12.2 |
| block-S4 | [0, 1, 2, 3] | 3.3578 [3.3436, 3.3721] | 28.73 | 3.39 [2.82, 3.96] | 1.21 [0.82, 1.59] | 22.5 |
| block-S4-qr16 | [1, 2, 3] | 4.0919 [3.2460, 4.9378] | 62.05 | 2.64 [-0.99, 6.27] | 0.68 [0.31, 1.06] | 28.1 |
| block-S4-qr4 | [1, 2, 3] | 3.3997 [3.3572, 3.4422] | 29.96 | 1.60 [0.72, 2.48] | 1.53 [1.13, 1.93] | 28.2 |
| block-S4-qr64 | [1, 2, 3] | 4.6146 [2.7579, 6.4713] | 123.46 | 3.58 [-3.37, 10.53] | 0.91 [-1.83, 3.64] | 28.1 |
| full | [0, 1, 2] | 3.3664 [3.3380, 3.3948] | 28.98 | 0.79 [0.61, 0.98] | 1.34 [0.94, 1.74] | 41.7 |

| variant vs baseline | Δ val loss (paired, 95% CI) | H2 (loss) | H1 (magnitude) |
|---|---|---|---|
| baseline | +0.0691 [+0.0578, +0.0804] | not supported | supported |
| block-S4-qr16 | +0.7337 [-0.1016, +1.5691] | inconclusive | inconclusive |
| block-S4-qr4 | +0.0415 [-0.0267, +0.1098] | inconclusive | supported |
| block-S4-qr64 | +1.2564 [-0.5731, +3.0860] | inconclusive | inconclusive |
| full | +0.0067 [-0.0192, +0.0327] | inconclusive | supported |
