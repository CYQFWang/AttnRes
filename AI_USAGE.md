# AI usage ledger (spec §4.3)

Consequential interactions only. Excerpts are in `logs/agents/`. Data egress is listed in `logs/agents/DATA_EGRESS.md`.
Phases: **P1** paper understanding / audit / planning, **P2** implementation / testing / debugging / runs, **P3** improvement design / analysis / adversarial review.
"Decision" records what the delegating member did with the agent's proposal, as visible in the session. "Human verification" lists the checks that were performed.

## A. Track S — Member A (lwb); tool: Claude Code CLI, model Claude Opus 5.5 (`claude-opus-5-5`), default settings, session 2026-11-18 … 11-23

| # | date | phase | delegated task | decision | human verification | evidence |
|---|---|---|---|---|---|---|
| 1 | 11-18 | P1 | Summarise the course requirements and the group discussion; propose a low-compute plan | **accepted** ("好，先写协议文档和代码骨架") |  | `logs/agents/track_S_claude_code_session.md` #1 |
| 2 | 11-18 | P1/P3 | Review whether "magnitude growth" is a fair metric | **accepted**: M2/M3 metrics added next to M1 |  | `PROTOCOL.md` §6.1 |
| 3 | 11-19 | P2 | Protocol draft and code skeleton (model, data, training, tests, smoke test) | **accepted** | smoke test re-run on 2026-11-30 in the clean venv: 48 unit tests pass, all variants PASS | `tests/`, `scripts/smoke.sh`, commit `28fdaa5` |
| 4 | 11-19 | P2 | Throughput fix: cached unit-RMS keys, norm weight folded into the query | **accepted** (3× speed-up) | automated: logits and gradients match the literal formula within 1e-5 (`test_cached_key_path_equals_reference`) | `src/attnres/model.py` |
| 5 | 11-19 | P2 | Launch bugs (run-id collision; YAML `1e-3` parsed as string) | **accepted** fixes | failed launches preserved in `logs/queue.jsonl`, `logs/failed_attempt1/` | `logs/incidents.jsonl` |
| 6 | 11-19 | P1/P3 | Session plan + protocol amendments §13–§14, written before the runs | **accepted**; the member set the budget (8×A100, 7 h) |  | `PROTOCOL.md` §13–§14 |
| 7 | 11-19 | P3 | Diagnose pilot A divergence (routing collapse); post-hoc follow-up §15 | **accepted** |  | `PROTOCOL.md` §15, `results/explore-v1/` |
| 8 | 11-19 | P3 | Critical review of the agent's own pre-registered H1 metric | **modified**: the verdict stays "not supported"; a labelled post-hoc metric is added next to it, not as a replacement | presented in report §4.2 as "pattern reproduced; pre-registered metric failed" | `docs/RESULTS.md` §3.2, `results/posthoc_metrics.json` |
| 9 | 11-20 | P3 | The member asked about idea C ("改进C呢"), which the agent's summary had under-reported; the agent identified a confound and proposed two de-confounding experiments | **accepted and widened**: the member chose to run *both* ("两个都跑"), restricted to GPUs 6–7 | the member reviewed the confound explanation before approving | `PROTOCOL.md` §16, `results/vit-c2*`, `results/mlm-v1` |
| 10 | 11-20 | P1/P2 | 9-hour plan (§17): test-split reruns, paper ablations, improvement D, XL, FineWeb | **accepted** |  | `PROTOCOL.md` §17, `scripts/stage8.py` |
| 11 | 11-20 | P2 | Recovery after container disconnect; checkpoint-resume | **accepted** | automated: resumed run bit-identical to an uninterrupted one (CPU) | `logs/incidents.jsonl`, `scripts/recover.sh` |
| 12 | 11-21 | P2/P3 | §19 polishing runs; watchdog misfire found and logged | **accepted** |  | `PROTOCOL.md` §19, `logs/incidents.jsonl` |
| 13 | 11-23 | P1 | The member checked whether Track S used Qwen ("我们的实验是在qwen上开展的吗") | **clarification**: Track S trains its own decoder; Track Q is Qwen3-shaped. This prompted the two-track framing | the member cross-checked against the teammate's code | session #11 |
| 14 | 11-23 | P2 | Integrate Track Q; complete the grading-criteria package (scope, data, licences, security, registry export, claims-to-artifacts, clean environment, report, slides) | **modified**: the member had the deck reworked (Track S and Track Q presented separately, the paper's terminology, ideas A–C explained); the team then edited the presented deck by hand | the team reviewed and edited the deck; `bash scripts/smoke.sh` re-run on 2026-11-30 (pass) | this commit series |

## B. Track Q — Member B (junchang)

Key prompts recorded by Member B, verbatim: `logs/agents/track_Q_prompts.md` (commit `5a11e49`). The rows below restate them in the ledger fields.

| # | date | phase | delegated task | decision | human verification | evidence |
|---|---|---|---|---|---|---|
| B1 | before 11-20 | P1 | Project framing: study AttnRes and its variants with smaller models; (1) reproduce the paper's main conclusions, (2) broader experiments for insight, (3) own modifications (paper §5.3 component designs, Table 5); focus on the architecture |  |  | `logs/agents/track_Q_prompts.md` prompt 1 |
| B2 | before 11-20 | P2 | Implement `train.py`: `multipack_loader.py` data on a test subset, model from `modeling_qwen3_attnres.py`, bf16, cosine schedule over one epoch with 500 warm-up steps, peak LR 5e-4, SmolLM2-360M tokenizer with 32k context, handling of texts longer than `max_len`; "remind me if I miss something I need to decide" | **accepted**: `train.py` trains every Track Q run |  | `logs/agents/track_Q_prompts.md` prompt 2, `src/attnres_qwen3/train.py` (in commit `2d889ce`, 2026-11-20) |

## C. Report — Member C (Qiao Zhao); tool: ChatGPT

| # | date | phase | delegated task | decision | human verification | evidence |
|---|---|---|---|---|---|---|
| C1 | 11-30 | P3 | Report writing: ICML-format version of the combined report | **accepted** | the report compiles to 7 pages; results and figures taken from the project materials | `report/report.tex` (commit `5789e49`) |

## Critical-review episodes (spec §4.3, at least one required)

1. **Agent's own metric rejected as sole evidence (#8).** The agent had pre-registered the growth ratio G. When it judged Block "not supported" against clearly bounded per-layer curves, the proposal *"replace G by a better metric"* was **not** accepted. The pre-registered verdict stays in every table, and the post-hoc ratio is shown next to it, labelled post hoc. Reason: changing a decision rule after seeing results would invalidate the pre-registration.
2. **Scope decision by the member (#9).** The agent's first summary under-reported idea C. The member questioned it. The agent proposed de-confounding, and the member widened the plan to both experiments under a GPU restriction. This decision changed the improvement conclusions: the ViT drop is not an over-fitting artefact.
3. **Teammate code vs agent claim (#13).** The member verified that the two tracks use different models before integration. This prevented mislabelling Track S as a Qwen study.
