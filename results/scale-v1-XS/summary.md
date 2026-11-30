# scale-v1-XS

| variant | seeds | val loss (mean [95% CI]) | val ppl | growth ratio (input) | growth ratio (output) | min/run |
|---|---|---|---|---|---|---|
| baseline | [0, 1, 2] | 3.5888 [3.5853, 3.5923] | 36.19 | 2.91 [2.80, 3.02] | 4.00 [2.87, 5.12] | 8.0 |
| block-S4 | [0, 1, 2] | 3.5435 [3.5310, 3.5559] | 34.59 | 4.67 [3.45, 5.89] | 1.47 [1.21, 1.73] | 12.7 |

| variant vs baseline | Δ val loss (paired, 95% CI) | H2 (loss) | H1 (magnitude) |
|---|---|---|---|
| block-S4 | -0.0453 [-0.0572, -0.0334] | supported | not supported |
