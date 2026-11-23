# Track S — coding-agent session excerpts (sanitised)

| field | value |
|---|---|
| tool | Claude Code (CLI), model Claude Opus 5.5 (`claude-opus-5-5`); one long session 2026-11-18 … 2026-11-23, resumed after container disconnects |
| settings | default; auto mode for tool calls; the user granted GPU budgets explicitly (8×A100 for 7 h, then 9 h; 4×A100 for 5 h). Long jobs were stopped by a watchdog |
| who delegated | Member A (lwb) |
| what is recorded | the user's prompts (verbatim, Chinese with English gloss) and a short summary of the agent's output and the artefacts it produced. No hidden reasoning is recorded |

| # | date | user prompt (excerpt) | agent output (summary) | artefacts |
|---|---|---|---|---|
| 1 | 11-18 | 「请你总结课程要求，总结小组讨论，然后给出我可行的方案。我希望训练量和时间不要太长」 (summarise the course requirements and our group discussion; propose a feasible, low-compute plan) | summary; scaled-faithful plan (16-layer ~28M model, WikiText-103, Block/Full vs PreNorm, 3 seeds); warned that the magnitude metric is partly true by construction for AttnRes; 3 improvement ideas | chat only |
| 2 | 11-19 | 「好，先写协议文档和代码骨架」 (write the protocol and the code skeleton) | `PROTOCOL.md` v0.1, `src/attnres/*`, 20 unit tests, smoke test, aggregation; found and fixed its own stale-metric bug in aggregation | commits `28fdaa5` (history import), `tests/test_model.py` |
| 3 | 11-19 | 「你可以用8张gpu跑，但是只能跑7个小时…」 (use 8 GPUs, max 7 h, plan and run) | benchmark showed Full AttnRes at 2 h/run → mathematically identical cached-key rewrite (3× faster) with gradient-equality test; protocol v0.2–v0.3 amendments before runs; automated pipeline with pre-registered selection rules | `PROTOCOL.md` §13–§14, `scripts/pipeline.py`, `logs/selected_*.json` |
| 4 | 11-19 | (pipeline running) | pilot A diverged; agent diagnosed routing collapse from curves + entropy, kept the pre-registered full test, added an explicitly post-hoc follow-up | `PROTOCOL.md` §15, `results/explore-v1` |
| 5 | 11-19 | — | pre-registered H1 metric judged Block "not supported"; agent identified the flawed denominator and added a labelled post-hoc metric without changing the verdict | `docs/RESULTS.md` §3.2 |
| 6 | 11-20 | 「改进C呢」 (what about improvement C?) | identified the ViT result as confounded (memorisation regime); proposed two de-confounding experiments | chat |
| 7 | 11-20 | 「两个都跑，用gpu6,7，不限时」 (run both on GPUs 6–7) | pre-registered §16 with interpretation rules fixed in advance; MLM + regularised/short ViT runs | `PROTOCOL.md` §16 |
| 8 | 11-20 | 「接下来你有9小时的8卡使用时间。请自行做好规划…」 (9 h on 8 GPUs, plan yourself) | §17 plan: test-split reruns, paper ablations, improvement D with selection rule and disjoint confirmation seeds, XL, FineWeb | `PROTOCOL.md` §17, `scripts/stage8.py` |
| 9 | 11-20 | 「刚刚容器断了，现在可以继续」 (the container disconnected) | marked 8 killed runs in the registry (not deleted), added checkpoint-resume with a bit-exact CPU test, re-queued | `logs/incidents.jsonl`, `scripts/recover.sh` |
| 10 | 11-21 | 「现在有5小时的gpu4-7…继续打磨」 (5 h on GPUs 4–7, keep polishing) | §19: 5-seed paper ablation, D4 cost on CLM, D4 at size L with test split; watchdog misfire found and logged | `PROTOCOL.md` §19 |
| 11 | 11-23 | 「我们的实验是在qwen上开展的吗」 (were our experiments on Qwen?) | clarified: Track S trains its own decoder from scratch; only the GPT-2 tokenizer is reused | chat |
| 12 | 11-23 | 「这是我的小组成员完成的部分…整合…完成grading criteria的要求」 (integrate the teammate's part; complete the grading criteria) | subtree merge of Track Q with history; scope contract; data/licence/security files; full registry export; claims-to-artifacts table; clean-environment lockfile; report and slides | this commit series |

## Representative output excerpt (interaction 4, verbatim from the agent's message)

> A 不是代码 bug，是训练不稳定：warmup 达到峰值学习率时 loss 从 6.0 跳到 7.9，梯度范数尖峰到 26，之后一直没恢复。… A 的深度注意力塌缩成接近 one-hot（归一化熵 0.33，Block 是 0.83）… 预注册的阶段 4（A 的三种秩 × seed 1–3）照常跑完，不中途砍掉。

(Gloss: A is not a code bug but a training instability… depth attention collapsed to near one-hot… the pre-registered stage 4 is run unchanged.)
