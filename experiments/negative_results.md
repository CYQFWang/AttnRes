# Negative and failed experiments

| Date | run_id(s) | What | Outcome / reason |
|---|---|---|---|
| 2026-11-19 | pilot-v1 block-S4-qr16 | Idea A pilot: low-rank input-dependent query | val 4.472 vs 3.357; loss spike at end of warmup, depth-routing collapse (entropy 0.31) |
| 2026-11-19 | pilot-v1 block-S4-rb2 | Idea B pilot: recency bias b=2 | +0.107 vs Block-S4; stable but worse; not pursued |
| 2026-11-19 | improve-v1 (9 runs) | Idea A full test r ∈ {4,16,64}, seeds 1–3 | worse in 9/9 runs; instability grows with rank |
| 2026-11-19 | explore-v1 (9 runs) | Post-hoc fixes for A | cap 5: +0.165; query LR ×0.1: +0.013 [+0.007,+0.018]; cap-only control: −0.002 |
| 2026-11-19/20 | vit-v1, vit-c2a, vit-c2b | Idea C: Block AttnRes in ViT/CIFAR-100 | −2.3 / −1.8 / −1.4 pp accuracy; not explained by over-fitting |
| 2026-11-20 | mlm-v1 (10 runs) | Idea C: Block AttnRes in bidirectional MLM | +0.666 [+0.259,+1.072]; routing collapse within 200 steps |
| 2026-11-20 | mlm-pilot full-bidir, cap5, lr1e-3 | D pilots not selected | Full 2.752, cap 5 2.734, lr 1e-3 2.953 (vs D4 2.506) |
| 2026-11-20/21 | clm-check (seeds 1–5) | D4 on causal LM | +0.027 [+0.008,+0.046] vs Block: small real cost in CLM |
| 2026-11-21 | mlm-improve-test | Rerun of MLM confirmation | baseline/Block not reproducible run to run (one baseline +0.28, one Block −0.88); D4 within ±0.034 |
