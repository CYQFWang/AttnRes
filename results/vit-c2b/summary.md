# vit-c2b

| variant | seeds | val acc | val loss | test acc | clean-train acc | growth ratio (input) |
|---|---|---|---|---|---|---|
| baseline | [0, 1, 2] | 50.93 [49.61, 52.25] | 1.8476 | 51.79 | 67.09 | 1.97 [1.88, 2.05] |
| block-S4 | [0, 1, 2] | 49.53 [48.21, 50.86] | 1.9347 | 50.05 | 67.67 | 1.44 [0.70, 2.17] |

| variant vs baseline | Δ val acc (pp, paired 95% CI) | Δ val loss | verdict (acc) | growth lower in all seeds |
|---|---|---|---|---|
| block-S4 (seeds [0, 1, 2]) | -1.39 [-2.27, -0.52] | +0.0871 [+0.0659, +0.1083] | not supported | True |
