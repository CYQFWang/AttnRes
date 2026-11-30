# ablation-v1

| variant | seeds | val loss (mean [95% CI]) | val ppl | growth ratio (input) | growth ratio (output) | min/run |
|---|---|---|---|---|---|---|
| baseline | [0, 1, 2] | 3.4264 [3.4026, 3.4503] | 30.77 | 2.91 [2.72, 3.11] | 4.25 [0.84, 7.65] | 12.2 |
| block-S16 | [0] | 3.3648 [nan, nan] | 28.93 | 5.84 [nan, nan] | 1.72 [nan, nan] | 17.8 |
| block-S2 | [0] | 3.3418 [nan, nan] | 28.27 | 2.22 [nan, nan] | 1.65 [nan, nan] | 29.0 |
| block-S4 | [0, 1, 2] | 3.3597 [3.3348, 3.3845] | 28.78 | 3.34 [2.30, 4.38] | 1.09 [0.87, 1.30] | 22.5 |
| block-S4-nokeynorm | [0] | 3.3606 [nan, nan] | 28.81 | 1.39 [nan, nan] | 1.11 [nan, nan] | 20.8 |
| block-S8 | [0] | 3.3547 [nan, nan] | 28.64 | 7.04 [nan, nan] | 1.21 [nan, nan] | 19.4 |
| full | [0, 1, 2] | 3.3664 [3.3380, 3.3948] | 28.98 | 0.79 [0.61, 0.98] | 1.34 [0.94, 1.74] | 41.7 |

| variant vs baseline | Δ val loss (paired, 95% CI) | H2 (loss) | H1 (magnitude) |
|---|---|---|---|
| block-S16 | -0.0528 [+nan, +nan] | inconclusive | not supported |
| block-S2 | -0.0758 [+nan, +nan] | inconclusive | supported |
| block-S4 | -0.0668 [-0.0830, -0.0505] | supported | not supported |
| block-S4-nokeynorm | -0.0570 [+nan, +nan] | inconclusive | supported |
| block-S8 | -0.0629 [+nan, +nan] | inconclusive | not supported |
| full | -0.0600 [-0.0697, -0.0504] | supported | supported |
