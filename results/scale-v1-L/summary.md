# scale-v1-L

| variant | seeds | val loss (mean [95% CI]) | val ppl | growth ratio (input) | growth ratio (output) | min/run |
|---|---|---|---|---|---|---|
| baseline | [0, 1, 2] | 3.3606 [3.3484, 3.3728] | 28.81 | 2.68 [2.59, 2.78] | 5.11 [3.57, 6.65] | 15.7 |
| block-S4 | [0, 1, 2] | 3.2802 [3.2724, 3.2879] | 26.58 | 1.66 [1.02, 2.30] | 0.90 [0.70, 1.11] | 28.9 |

| variant vs baseline | Δ val loss (paired, 95% CI) | H2 (loss) | H1 (magnitude) |
|---|---|---|---|
| block-S4 | -0.0804 [-0.0901, -0.0708] | supported | supported |
