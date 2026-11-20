# vit-v1

| variant | seeds | val acc | val loss | test acc | clean-train acc | growth ratio (input) |
|---|---|---|---|---|---|---|
| baseline | [0, 1, 2] | 55.29 [54.61, 55.96] | 2.8885 | 56.14 | n/a | 2.17 [1.90, 2.43] |
| block-S4 | [0, 1, 2] | 52.98 [52.15, 53.81] | 3.1641 | 54.05 | n/a | 1.52 [1.07, 1.97] |

| variant vs baseline | Δ val acc (pp, paired 95% CI) | Δ val loss | verdict (acc) | growth lower in all seeds |
|---|---|---|---|---|
| block-S4 (seeds [0, 1, 2]) | -2.31 [-2.48, -2.13] | +0.2757 [+0.0915, +0.4598] | not supported | True |
