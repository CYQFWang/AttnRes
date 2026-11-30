# Contributions

Built from verifiable evidence (git history, registries, documents).

| member | role | main contributions | evidence |
|---|---|---|---|
| Member A — Weibin Li (lwb) | Track S lead; integration | Track S protocol and pre-registration (PROTOCOL §1–§19); Track S implementation and tests (with coding-agent assistance, see AI_USAGE A); all Track S runs (181 registered); improvements A–D; integration of both tracks, report and slides | commits on `main` except `2d889ce`; `experiments/registry*.csv`; `AI_USAGE.md` A |
| Member B — Junchang Wang (junchang) | Track Q lead | Qwen3-shaped AttnRes implementation (`src/attnres_qwen3/modeling_qwen3_attnres.py`, 51 checks); packed-data DDP training pipeline; reproduction R1–R7 at 77M–441M; removal experiments (early channel); variants V1–V5 and first-round designs D1–D6 | commits `2d889ce`, `5a11e49` (history preserved); `src/attnres_qwen3/`, `docs/TRACK_Q*.md`, `results/figures/qwen3/` |
| Member C — Qiao Zhao | Final report; presentation: background, agent use, conclusion | ICML-format final report; background and claim slides, coding-agent-use slide and conclusion of the team presentation | `report/report.tex` (commit `5789e49`); `presentation/attnres_deck.pptx` slides 1–4, 16, 18 |
| (group) | claim selection | choice of paper and claim; reproduction level; open-source data and ViT/encoder scope idea | `../disscusion.md` (group chat summary) |
