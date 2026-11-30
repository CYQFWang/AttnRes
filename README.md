# Attention Residuals: a two-track scaled-faithful reproduction and improvement study (CISC8006)

We test one claim of *Attention Residuals* (Kimi Team, arXiv:2603.15031):

> **AttnRes improves causal language-modelling performance and stabilises depth-wise training dynamics
> (bounded hidden-state/output magnitude growth across depth) relative to a PreNorm residual baseline.**

The claim is tested in **two independent tracks**. Each has its own implementation, data, tokenizer and model family, so the claim is replicated across implementations and not only re-run.

| | **Track S** — small decoder, pre-registered protocol (repo root) | **Track Q** — Qwen3-shaped models, mechanism study (`src/attnres_qwen3/`, `docs/TRACK_Q*.md`) |
|---|---|---|
| owner | Weibin Li (Member A) | Junchang Wang (Member B) |
| model | own GPT-style decoder (PreNorm RMSNorm, RoPE, SwiGLU), 9.6M–113M non-emb. params | dense Qwen3-shaped decoder (GQA, tied emb.), 77M–441M non-emb. params |
| data / tokens | WikiText-103 (118M tok, 1 epoch); FineWeb-Edu (590M tok); GPT-2 BPE | cosmopedia-v2, SmolLM2 tokenizer; 0.54B–6.2B tok |
| beyond causal LM | bidirectional MLM, ViT/CIFAR-100 | — |
| evidence style | pre-registered rules, ≥3 seeds, paired 95% CIs, run registry | 1–3 seeds, depth ladder, removal experiments on trained checkpoints |
| main documents | `PROTOCOL.md`, `docs/RESULTS.md`, `results/TABLES.md` | `docs/TRACK_Q.md`, `docs/TRACK_Q_REPRODUCTION.md`, `docs/TRACK_Q_VARIANTS.md` |

**Combined write-up: [`report/report.pdf`](report/report.pdf)** (source `report/report.tex`). Slides: [`presentation/`](presentation/).
Every claim is mapped to its runs, configs and commands in [`results/CLAIMS_TO_ARTIFACTS.md`](results/CLAIMS_TO_ARTIFACTS.md).

## Main findings (both tracks)

| question | Track S | Track Q | verdict |
|---|---|---|---|
| lower causal-LM loss than PreNorm? | −0.067 [−0.083, −0.051] (3 seeds); test split −0.080; 4 sizes −0.045…−0.080; FineWeb −0.072 | −0.042 (0.6B); −0.049 ± 0.009 (0.15b, 3 seeds); −0.054/−0.067/−0.097 at 11/20/45 layers | **supported** (≈2–3× the paper's 0.020–0.026) |
| bounded magnitude growth? | baseline stream grows 2.1→7.5, Block resets every block; pre-registered scalar metric failed (flawed denominator) | baseline grows 1.2→12.8, Block sawtooth; a one-block model grows like the baseline yet gains | **reproduced**: same pattern as the paper's figure in both tracks; not needed for the gain. Track S's pre-registered scalar metric was not met (flawed denominator, `results/TABLES.md` T1) |
| more uniform gradients? | first-layer spike removed; late layers grow | only for the hidden-state gradient (7.2×→3.8×); weight grads and AdamW updates are not more uniform | **partly** |
| content-dependent weights matter (paper ablation) | static mixing +0.029 [+0.017, +0.041] (5 seeds) | static mixing keeps 48% of the gain | **reproduced** |
| Block ≈ Full | Full −0.060 vs Block −0.067 | Block = 94% of Full (0.6B); Full lags early | **reproduced** |

**Improvements.** Track S: A (input-dependent low-rank query), B (recency bias) and C (beyond causal LM) are negative. Each failure was diagnosed as *depth-routing collapse*. D (depth-query LR ×0.1) repairs the collapse and makes AttnRes beat the baseline on MLM at two sizes, at a small cost in causal LM. Track Q: removal experiments show that long-range depth reading is one *early channel*. V2, a 3-source early-channel design with separate Q and K/V routers, matches or beats Block at every depth with a constant 3 sources.

## Repository map

```
README.md                  this file
report/                    final report (LaTeX + PDF); presentation/ slides
PROTOCOL.md                Track S protocol, decision rules, all amendments (§13–§19)
docs/                      SCOPE.md (claim contract), RESULTS.md (Track S write-up), TRACK_Q*.md (Track Q write-ups),
                           DEMO.md, PEER_AUDIT.md, FREEZE_CHECKLIST.md, AMENDMENTS.md, data cards
data/README.md             provenance, licences, preparation and checksums of every dataset (both tracks)
environment/               locked environment (clean-venv lockfile) + setup notes
src/attnres/, src/attnres_vit/   Track S implementation;  src/attnres_qwen3/  Track Q implementation;  tests/  unit tests
scripts/                   Track S: smoke.sh, train orchestration, report_tables.py, make_figures.py, demo_eval.py;
                           Track Q: qwen3_data_stats.py
configs/                   Track S configs;  experiments/  registries, job lists, code snapshots, negative results
runs/                      Track S per-run outputs (config, meta, metrics, final, dynamics)
results/                   Track S tables (TABLES.md), figures (Track Q: figures/qwen3/), CLAIMS_TO_ARTIFACTS.md (both tracks)
logs/                      queue/pipeline logs, incidents;  logs/agents/  agent-interaction excerpts (both tracks), data-egress list
AI_USAGE.md  CONTRIBUTIONS.md  LICENSES.md  SECURITY.md  .env.example
```

## Setup (clean environment)

```bash
uv venv .venv --python 3.12 && source .venv/bin/activate      # or python -m venv
uv pip install -r environment/requirements.lock.txt           # exact versions used for the final checks
export ATTNRES_DATA=/path/to/datasets                          # see data/README.md
```

## One-command checks

```bash
bash scripts/smoke.sh                                   # Track S: unit tests + 60-step runs of all variants (CPU, ~1 min)
python src/attnres_qwen3/modeling_qwen3_attnres.py --test   # Track Q: correctness checks of the Qwen3 AttnRes model
```

## Reproduce tables and figures from saved outputs (no GPU)

```bash
python scripts/report_tables.py     # results/TABLES.md   (all Track S numbers)
python scripts/make_figures.py      # results/figures/
```
Track Q numbers and figures are in `docs/TRACK_Q_REPRODUCTION.md`, `docs/TRACK_Q_VARIANTS.md` and `results/figures/qwen3/`; their sources are listed in `results/CLAIMS_TO_ARTIFACTS.md`.

## Training (GPU)

- Track S, one run: `PYTHONPATH=src python -m attnres.train --config configs/base.yaml --set model.residual=block train.seed=0`
- Track S, the exact job lists of every session: `experiments/jobs/*.txt`
- Track Q: `torchrun --nproc_per_node N src/attnres_qwen3/train.py --preset 0.15b --mode block ...` (flags in `docs/TRACK_Q_VARIANTS.md`, App. D)

## Record keeping

- `experiments/registry.csv`: every Track S run, including failed and killed ones.
- `experiments/registry_full.csv`: the same runs with all fields the course requires (commit, config, data version, seed, hardware, runtime, cost, status, metrics, artifact path).
- Also: `experiments/negative_results.md`, `logs/incidents.jsonl`, `AI_USAGE.md`, `CONTRIBUTIONS.md`.
