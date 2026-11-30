# Scope contract and claim map (both tracks)

## 1. Paper (eligibility disclosure, spec §2.3)

| item | value |
|---|---|
| citation | Kimi Team, *Attention Residuals*, technical report, arXiv:2603.15031 (2026). Primary source: https://arxiv.org/abs/2603.15031 (TeX source and PDF in `../Attention-Residuals`, `../attention_residuals_texsource`) |
| official code | github.com/MoonshotAI/Attention-Residuals @ `85e2231`: README, PDF and PyTorch-style **pseudocode only**, no training code |
| third-party code | none used for the method. Track Q builds on HF `transformers` Qwen3 modelling code (Apache-2.0); Track S is written from scratch |
| data / model access | public HF datasets only (WikiText-103, FineWeb-Edu, CIFAR-100, cosmopedia-v2); no pretrained weights; tokenizers GPT-2 (MIT) and SmolLM2 (Apache-2.0). See `data/README.md` |
| licences | see `LICENSES.md`; all permit research use; no redistribution of data in this repository |
| hardware / runtime / storage / API cost | Track S: A100-80GB, ≈70 GPU-h over 181 registered runs, ≈2 GB datasets, ≈10 GB checkpoints, no paid API. Track Q: not recorded |
| metrics / baselines | validation cross-entropy (nats/token) and perplexity, compared with a PreNorm residual baseline of identical size and budget; depth-wise RMS and gradient profiles |
| risks | (i) at small scale the gain might fall inside seed noise, so we use ≥3 seeds and paired CIs; (ii) "output magnitude" is not precisely defined in the paper; (iii) Muon/MoE/1T-token setting cannot be matched; (iv) no official training code |
| fallback scope | component tier: the Block AttnRes module alone (forward equations, S=1 ≡ Full equivalence, zero-init ≡ uniform mixing) against the paper's equations and pseudocode, which is fully covered by `tests/` and the Track Q `--test` suite |

## 2. Target claim (frozen; `PROTOCOL.md` §1)

> We reproduce the reported relation that AttnRes improves causal language modelling performance and stabilises
> depth-wise training dynamics on an open-source language-modelling dataset, using a scaled-faithful decoder-only
> Transformer implementation, measured by validation perplexity and output-magnitude growth.

**Tier: scaled-faithful**, in two independent implementations (Track S, Track Q). The research question and the comparison are those of the paper (Block/Full AttnRes vs PreNorm at identical hyperparameters chosen for the baseline). The scale is reduced by about 10³ in tokens.

## 3. Claim map (Week-4 deliverable)

| element | paper | Track S operationalisation | Track Q operationalisation |
|---|---|---|---|
| system tested | Block AttnRes (N≈8), Full AttnRes | Block S=4 sublayers (8 blocks), Full; 16×384 main model | Block 3–4 layers/block (7–9 sources), Full; 20×576 and 28×1024 |
| assumptions | PreNorm dilution causes uncontrolled growth and dilutes early layers; softmax depth mixing fixes it | same | same; additionally tested *which* sources are used (removal tests) |
| baseline | PreNorm, identical hyperparameters (tuned for the baseline) | PreNorm, LR tuned on the baseline only (seed 100) | PreNorm, same config and seed |
| data / split | in-house mix; held-out validation | WikiText-103 official train/val/test; FineWeb-Edu disjoint-document splits | cosmopedia-v2, 4000 held-out documents |
| metric, direction | validation loss, lower is better (Table 1: −0.020…−0.032); output magnitude per block (Fig. 5b); gradient magnitude (Fig. 5c) | val loss/ppl (H2); per-layer RMS growth ratio (H1, pre-registered); per-layer grad-norm CV (H3) | val loss; hidden/MLP-output RMS profiles; hidden-state and weight gradients; AdamW update size |
| expected result | AttnRes < baseline at every size; bounded periodic magnitudes; more uniform gradients | Δ < 0 with 95% CI below 0; growth ratio lower in all seeds | gap ≥ 0.02 nats at every evaluation; no upward magnitude trend for Block |
| confounders | scale, optimiser, architecture | LR choice (baseline-tuned), GPU non-determinism (measured ±0.01), short training | one seed at 0.6B; Block seed sensitivity (sd 0.013–0.016) |
| evidence / decision rule | — | PROTOCOL §6.2: supported / not supported / inconclusive from paired t-CIs; H1 by growth ratio in all seeds | qualitative pre-stated expectations per claim (R1–R7), seed spread as noise floor |
| compute ceiling | — | 12 A100-h planned (§4.6); later sessions granted 8×A100 for 7 h + 9 h and 4×A100 for 5 h (§13–§19) | not recorded in its repository |

## 4. Status of the claim (separate from tier and fidelity, spec §3.1)

| part | Track S | Track Q |
|---|---|---|
| H2 loss | **supported** (main, test split, 4 sizes, FineWeb) | **supported** (3 seeds at 0.15B; lower at every evaluation at 0.6B) |
| H1 magnitude | **reproduced**: same pattern as the paper's figure (Fig. 1b); the pre-registered scalar metric was not met (flawed denominator, `results/TABLES.md` T1) | **reproduced**: same bounded sawtooth; not needed for the gain |
| overall (rule §6.2: H1 and H2 for Block) | loss supported, magnitude pattern reproduced; formally **partially supported** under rule §6.2 because the pre-registered H1 scalar was not met | — |

Fidelity limitations: dense instead of MoE/KDA-MLA; AdamW instead of Muon; ≤6.2B instead of ≥38B tokens; cosine instead of WSD schedule. See `PROTOCOL.md` §7 and `docs/TRACK_Q_REPRODUCTION.md` §2.
