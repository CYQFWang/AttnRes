# mlm-v1

| variant | seeds | val loss (mean [95% CI]) | val ppl | growth ratio (input) | growth ratio (output) | min/run |
|---|---|---|---|---|---|---|
| baseline-bidir | [0, 1, 2] | 2.6035 [2.4844, 2.7226] | 13.52 | 2.01 [1.76, 2.26] | 6.18 [-2.95, 15.31] | 12.7 |
| block-S4-bidir | [0, 1, 2] | 3.1527 [2.5007, 3.8048] | 23.97 | 24.50 [-22.96, 71.96] | 1.34 [0.85, 1.83] | 23.0 |

| variant vs baseline | Δ val loss (paired, 95% CI) | H2 (loss) | H1 (magnitude) |
|---|---|---|---|
| block-S4-bidir | +0.5492 [-0.0798, +1.1781] | inconclusive | not supported |
