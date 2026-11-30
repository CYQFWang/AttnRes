# Reproduction Protocol — Attention Residuals (scaled-faithful)

| | |
|---|---|
| Status | **v0.2** (2026-11-19) — amended before any real run (see §13); runs started under v0.2 |
| Paper | Kimi Team, *Attention Residuals*, technical report, arXiv:2603.15031 (2026) |
| Official repo | github.com/MoonshotAI/Attention-Residuals @ `85e2231` — contains the paper PDF, README and PyTorch-style pseudocode only; **no training code**. Our implementation is a rebuild from the paper (Sec. 3, Fig. "code", Sec. 5). |
| Reproduction level | **Scaled-faithful** (same research question and fair same-budget comparison; ~1000× fewer tokens, dense ~28M-param model) |
| Course | CISC8006 course project |

Everything marked **[FREEZE]** must not change after the `protocol-v1` tag. Any later change is
written to §12 (change log) with its reason, and earlier runs stay in the registry.

---

## 1. Claim

> **[FREEZE]** We will reproduce the reported relation that AttnRes improves causal language
> modeling performance and stabilizes depth-wise training dynamics on an open-source language
> modeling dataset (WikiText-103), using a scaled-faithful decoder-only Transformer
> implementation, measured by validation perplexity and output magnitude growth.

The claim splits into two separately-judged parts. **H1 (dynamics) is primary** and **H2 (loss) is secondary**:
in the paper, AttnRes only lowers validation loss by about 0.02 to 0.03 nats (Table 1/ablation), and at our scale a gap that small may fall inside the variation between seeds.

| ID | Paper statement | Paper evidence | What we measure |
|---|---|---|---|
| H1 | "Baseline suffers from PreNorm dilution: hidden-state magnitudes grow monotonically with depth … Block AttnRes confines this growth within each block … bounded periodic pattern" | Sec. 5.2, Fig. "Training dynamics" (b) | per-layer RMS of the hidden state each layer reads (§6.1) |
| H2 | "AttnRes achieves consistently lower validation loss throughout training" | Sec. 5.2 Fig. (a); Table 1 (194M–528M: −0.020 to −0.032 for Full, −0.020 to −0.026 for Block) | final validation loss / perplexity |
| H3 (descriptive) | "Baseline … disproportionately large gradients in the earliest layers; AttnRes … substantially more uniform gradient distribution" | Sec. 5.2 Fig. (c) | per-layer gradient norm, coefficient of variation across layers |

## 2. Reproduction level and fallback

- **Level:** scaled-faithful. The official code is not available, so we rebuild the method (Full and Block AttnRes) from the paper and compare it with a PreNorm baseline under identical hyperparameters, data and token budget. That is the same comparison protocol the paper uses ("all variants share identical hyperparameters selected under the baseline").
- **Fallback (if the budget or schedule is cut):** reduce to `n_layer=12, d_model=256`, 50M tokens, keeping all three variants and 3 seeds. The research question and decision rules stay unchanged.

## 3. Inherited dependencies (with sources and licences)

| Item | Source / version | Licence |
|---|---|---|
| WikiText-103 (raw, v1) | HF `Salesforce/wikitext`, config `wikitext-103-raw-v1` (fingerprints in `meta.json`) | CC BY-SA 3.0 |
| GPT-2 BPE tokenizer | HF `openai-community/gpt2` | MIT |
| PyTorch 2.8.0 (+CUDA 12.8) | pip | BSD-3 |
| Paper method | arXiv:2603.15031, pseudocode in the official README | per arXiv / repo |

Checksums (SHA-256) of the tokenised splits are in `$ATTNRES_DATA/wikitext103/meta.json` and copied to `docs/data_card.md`. Run `python -m attnres.data verify --dir …` to check them.

## 4. Experimental setup [FREEZE]

### 4.1 Data
- WikiText-103 raw, official train/validation/test splits, tokenised with GPT-2 BPE (no extra special tokens). Lines are concatenated in file order.
- Training samples random length-1024 windows (seeded). Evaluation uses all non-overlapping length-1024 windows of the split; the tail remainder is dropped and the exact token count is recorded.
- **Validation** is used for the LR selection (baseline only) and for the claim. **Test** is evaluated **once**, after freeze, with `--final-test`, and reported as a confirmation.

### 4.2 Model (all variants)
Decoder-only Transformer with PreNorm RMSNorm, RoPE, SwiGLU, no biases and tied embeddings.
`n_layer=16` (= 32 sublayers, the same depth as the paper's ablation model), `d_model=384`, 6 heads, FFN 1024, context 1024, vocab 50304. That gives 28.32M non-embedding parameters (47.64M including the tied embedding).
Initialisation: N(0, 0.02); residual-branch output projections scaled by 1/√(2·n_layer); **depth pseudo-queries initialised to 0** (paper Sec. 5).

### 4.3 Variants (only `model.residual` / `model.block_size` differ)
| Name | Definition |
|---|---|
| `baseline` | PreNorm residual `h ← h + f(norm(h))` |
| `full` | Full AttnRes: before every sublayer, softmax attention over {embedding, all previous sublayer outputs}; keys RMS-normalised; one extra aggregation before the final norm |
| `block-S4` | Block AttnRes with S=4 sublayers per block → N=8 blocks (paper's "Block (S=4)" and "N≈8") |

AttnRes adds 2·d parameters per sublayer (query + key RMSNorm weight) plus the final aggregation, i.e. 25,344 parameters (0.09%).

### 4.4 Training
AdamW (β=0.9/0.95, wd 0.1 on matrices only), grad-clip 1.0, bf16 autocast, linear warmup of 100 steps then cosine to 10%. Global batch 64×1024 = 65,536 tokens; 1,800 steps ≈ 118M tokens ≈ 1 epoch.

**LR selection (baseline only, as in the paper):** lr ∈ {1e-3, 2e-3, 3e-3, 4e-3, 6e-3} (amended v0.2), seed 100, full schedule. We pick the lowest final validation loss, and all variants reuse it. The sweep seed (100) is disjoint from the evaluation seeds. Sweep runs are registered under group `lrsweep-v1`.

### 4.5 Seeds and uncertainty
Seeds {0, 1, 2} for every variant. The seed controls both initialisation and data order, so the comparison is paired by seed. We report the mean, the 95% Student-t CI across seeds, and the **paired** difference vs the baseline with a 95% t-CI (df=2, t=4.303).

### 4.6 Compute limit
- Ceiling: **12 A100-GPU-hours** for the whole project (reproduction ≈ 4, improvements ≈ 5, slack 3). Hard per-run wall limit: 45 min.
- Measured throughput (A100-80GB, bf16, 40-step bench, cached-key implementation): baseline 163k tok/s (≈12 min/run, 15.5 GB), Block-S4 88k tok/s (≈22 min, 18.4 GB), Full 48k tok/s (≈41 min, 22.9 GB), Block-S4 + idea A (r=16) 71k tok/s (≈28 min).
- Session budget actually granted: 8 × A100 for 7 h wall-clock (hard stop by `scripts/watchdog.sh`).
- GPU-hours per run are logged automatically in the registry.

## 5. Implementation and evaluation checks (run before any real run)

`bash scripts/smoke.sh` runs all of these. The unit tests are in `tests/test_model.py`.

| Check | Why |
|---|---|
| Zero query ⇒ uniform weights ⇒ h = mean of sources | paper's init property |
| Vectorised depth attention = naive per-token formula (Eq. 2–4) | implementation |
| Key RMSNorm ⇒ weights invariant to rescaling a source | paper's motivation for RMSNorm |
| Block AttnRes with S=1 ≡ Full AttnRes (identical logits) | Block interpolates to Full (Sec. 3.2) |
| Block AttnRes = independent re-implementation of Eq. 5–6 for S ∈ {2,3,4,8}, incl. a ragged last block | block indexing |
| Baseline = explicit PreNorm recurrence | baseline |
| Causality for all variants | no future leakage through depth attention |
| Parameter overhead = (2L+1)·2d | matches "one RMSNorm + one query per layer" |
| **Known answer:** a uniform predictor over V tokens has perplexity exactly V; windows are shifted by one | evaluation code |
| 60-step synthetic run of every variant reduces val loss by > 0.5 nats | end-to-end |

## 6. Metrics and pre-registered decision rules [FREEZE]

### 6.1 Depth-wise dynamics (measured at the end of training on all 241 validation windows of 1024 tokens, in eval mode)
For sublayer j, with h_j the state it reads (before its PreNorm) and f_j its output:
- **M1 `input_rms`** — mean over tokens of RMS(h_j). Baseline: the residual stream. AttnRes: the depth-attention aggregate.
- **M2 `output_rms`** — RMS(f_j(h_j)). This is the mechanism behind "dilution": do deeper layers have to emit larger outputs?
- **M3 `acc_rms`** — the accumulated state after j (baseline: residual stream; Block: intra-block partial sum; Full: n/a).
- **M4 `layer_grad_norm`** — L2 norm of the gradient of each Transformer layer's parameters, averaged over the last 20 logged steps (every 10 steps).
- Per-layer curves use the pre-attention entries (even j), one point per Transformer layer, like the paper's x-axis.
- **Growth ratio G** = mean(M1 over the last 4 layers) / mean(M1 over the first 4 layers).

**Known ambiguity.** The paper does not define "output magnitude" precisely. For AttnRes, M1 is a convex combination of its sources, so it is bounded *by construction*. We therefore treat H1 as primarily M1 (closest to the paper's figure) and always report M2/M3 next to it. If M1 is favourable but M2 shows deep layers still emitting growing outputs, we say so in the difference analysis.

### 6.2 Decision rules (per AttnRes variant vs baseline, paired over seeds {0,1,2})
- **H1 supported** if G(variant) < G(baseline) for **all 3** seeds **and** the baseline's M1 increases monotonically with depth in the seed-mean curve (the phenomenon the paper describes). **Not supported** if G(variant) ≥ G(baseline) for all 3 seeds. Otherwise **inconclusive**.
- **H2 supported** if the 95% CI of the paired Δ val loss (variant − baseline) lies entirely below 0. **Not supported** if it lies entirely above 0. Otherwise **inconclusive**. We also compare the magnitude of Δ with the paper's −0.020 to −0.032.
- **H3** is descriptive: we report the coefficient of variation of M4 across layers, with no verdict.
- The overall claim is **supported** only if H1 and H2 are both supported for Block AttnRes. The verdicts for Full AttnRes are reported in the same way.

`scripts/aggregate.py` implements these rules. It recomputes G from the raw per-layer stats and lists duplicate and failed runs.

## 7. Known differences from the paper [FREEZE: list may only grow]

| Aspect | Paper | Ours | Expected effect |
|---|---|---|---|
| Model | Kimi Linear MoE, KDA/MLA hybrid attention, 194M–528M activated (scaling) / 3B activated (main) | dense Transformer, standard MHA + RoPE, ~28M non-embedding | smaller absolute gains possible |
| Tokens | 38.7B–119B (scaling), 1.4T (main) | ~118M | the magnitude-growth effect may be weaker in short training |
| Data | Kimi pre-training mix | WikiText-103 | — |
| Context | 8192 / 4096 | 1024 | — |
| Optimizer / schedule | Muon, WSD (main); cosine (scaling) | AdamW, cosine | — |
| Dynamics figure | from the 48B main model | from our 16-layer model | qualitative trend comparison only |
| Metric | val loss (nats, Kimi tokenizer) | val loss/ppl (GPT-2 tokens) | absolute values not comparable; only Δ is |
| Seeds | not reported (1 run per config) | 3 seeds, paired CIs | — |
| Baselines | + mHC, DenseFormer | not reproduced | out of scope |

## 8. Threats to validity
- Tautology of M1 for AttnRes (see §6.1). Mitigation: M2/M3.
- With only 3 seeds the CIs are wide, so H2 may end up inconclusive. That is an acceptable, honest outcome.
- One epoch on a small corpus: no repeated data, but the result may not extrapolate to large-scale pre-training.
- LR tuned for the baseline only. This favours the baseline (conservative, as in the paper).

## 9. Run plan

| Stage | Runs | Group | Est. GPU-h |
|---|---|---|---|
| Throughput benchmark | 3 variants × 30 steps | `bench` | < 0.1 |
| LR sweep (baseline) | 3 | `lrsweep-v1` | ≈ 0.6 |
| Reproduction | 3 variants × 3 seeds | `repro-v1` | ≈ 2–3 |
| Test-set confirmation | evaluated within the repro runs via `--final-test` *after* freeze | — | — |

Exact commands are in `scripts/run_repro.sh`.

## 10. Improvement plan (to be finalised in Weeks 8–9 from the reproduction results)
All ideas use the frozen reproduction baseline and budget. Pilots use seed 0 only; the full test uses seeds {0,1,2} plus ablations.

| # | Idea | Weakness addressed | Cost |
|---|---|---|---|
| A | **Low-rank input-dependent query** `q = w + Uᵀ(Vh)`, rank r ≪ d | The paper shows an input-dependent query helps (1.731 vs 1.737) but costs a d×d projection per layer | +2rd params/sublayer; ablate r ∈ {4, 16, 64} |
| B | **Recency-biased init / learnable temperature** for depth softmax | The zero init gives uniform weights, which dilutes the most recent layer early in training, whereas learned weights are strongly local (paper Sec. 5.4) | ~0 params |
| C | **Scope test on an encoder / ViT** (ViT-Tiny on CIFAR-100) | The paper evaluates causal LM only | 1 pilot, ~20 min/run |
| (D) | Value RMSNorm for Block AttnRes | Block values are sums of S outputs with uneven scale; only keys are normalised | ~0 params |

Plan: pilot A and B, then fully test the more promising one against `block-S4`. C is reported as a scope pilot.

## 11. Before freezing (checklist)
- [x] Data prepared; checksums copied to `docs/data_card.md` (2026-11-19; 117.9M / 247k / 283k tokens)
- [ ] `scripts/smoke.sh` passes on the team machine (passes on the dev server, 2026-11-19); environment locked
- [x] Throughput benchmark recorded in §4.6
- [ ] LR sweep finished; chosen lr written into `configs/base.yaml`
- [ ] Instructor approval of claim and level
- [ ] Tag `protocol-v1`

## 12. Change log
| Date | Change | Reason |
|---|---|---|
| 2026-11-19 | v0.1 draft | initial |
| 2026-11-23 | **Erratum (citation only, no rule changed):** the paper's scaling table is *Table 2* and the ablation table is *Table 4*; the dynamics figure is *Fig. 5*. Earlier text in §1, §7 and §10 calls them "Table 1" / "ablation table" / "Fig. Training dynamics". | found when integrating Track Q |
| 2026-11-21 | v0.7: §19 session 4 (tighten paper ablation & D4 CLM cost, D4 at size L, MLM test split) | GPUs 4–7 for 5 h |
| 2026-11-20 | v0.5: §17 session-3 plan (test confirmation, paper ablations, improvement D, XL, FineWeb) | 8×A100 for 9 h |
| 2026-11-20 | v0.4: §16 C2 (ViT regularised / short) + C3 (bidirectional MLM), pre-registered | de-confound idea C |
| 2026-11-19 | §15 exploratory stage 6 (post hoc, after pilot A diverged) | diagnose pilot A collapse |
| 2026-11-19 | v0.3: stage 5a (ViT scope pilot), 5b (mini scaling), written before stage-3 results (§14) | spare budget |
| 2026-11-19 | v0.2: cached-key implementation, LR sweep ×5 + Block sensitivity, ablation/pilot/full-test plan (§13) | 8×A100 for 7 h granted; Full AttnRes was 2 h/run |

## 13. Amendment v0.2 (2026-11-19, before any `lrsweep`/`repro` run)

1. **Implementation (no change to the method).** Bench v1 showed Full AttnRes at 15k tok/s (≈2 h/run).
   Since w·RMSNorm(v) = (w⊙g)·n(v) with n the parameter-free unit-RMS map, the normalised keys are now
   cached once per source and the norm weight is folded into the query. Weighted sums are accumulated
   source by source, and depth-attention sources are kept in fp32 (the same precision as the baseline's fp32
   residual stream). `tests/test_model.py::test_cached_key_path_equals_reference` checks that logits
   **and gradients** equal the literal stacked formula (Full, Block S∈{3,4}, no key-norm, ideas A/B).
   `torch.compile` fails with an internal Dynamo error on this model, so it is not used.
2. **LR sweep widened** to 5 values for the baseline, because 8 GPUs make it free in wall-clock time. Selection is unchanged:
   the lowest final validation loss of the *baseline*.
   A **pre-declared sensitivity check** runs Block-S4 at lr ∈ {1e-3, 2e-3, 4e-3} (group `lrsens-v1`, seed 100).
   It is **not** used for selection. It only answers whether the baseline-tuned LR disadvantages AttnRes.
3. **Additional pre-registered runs (stage 3, at the selected LR):**
   - Block-size ablation, seed 0: S ∈ {2, 8, 16} (paper Fig. block-size sweep), plus Block-S4 without key RMSNorm (paper ablation table). Group `ablation-v1`. Descriptive only.
   - **Pilot A** (low-rank input-dependent query, r=16) and **Pilot B** (learnable recency bias, init b=2.0, so the most recent source starts with weight ≈0.45 of 9 sources) on Block-S4, seed 0. Group `pilot-v1`.
4. **Pilot → full-test rule (fixed now).** The pilot with the lower seed-0 Δval loss vs Block-S4 (seed 0) gets the full test. If both pilots are worse than Block-S4, idea A is still fully tested and reported as a negative result.
   To avoid selecting and confirming on the same seed, the **full test uses seeds {1, 2, 3}**. It is compared paired against Block-S4 at seeds {1, 2, 3}, so Block-S4 and the baseline also get seed 3.
   The full test includes an ablation of the idea's single hyperparameter (A: r ∈ {4, 64}; B: b ∈ {0.5, 4.0}) on the same seeds. Group `improve-v1`.
   Decision: the improvement is **supported** if the 95% paired CI of Δval loss vs Block-S4 lies below 0, **not supported** if above, and **inconclusive** otherwise.
5. Test-split evaluation stays deferred to after the freeze (no `--final-test` in this session).

## 14. Amendment v0.3 (2026-11-19 17:56, written after the LR sweep and BEFORE any stage-3 result)

Remaining budget after stage 4 is about 4 h × 8 GPUs. Two extra stages are pre-registered (`scripts/stage5.py`); they start automatically when the pipeline finishes.

**5a — Idea C, scope pilot on vision (group `vit-v1`).** ViT on CIFAR-100: 32×32 images, 4×4 patches (64 tokens + CLS), 12 layers, d=192, 3 heads, MLP 768, learned absolute position embeddings, **bidirectional** attention, the same PreNorm-RMSNorm sublayers and the same AttnRes code. The CLS token after the final aggregation goes to a linear head.
- Data: HF `uoft-cs/cifar100`. 45k/5k train/val split of the official train set (fixed permutation, seed 0). Random crop (pad 4) and horizontal flip.
- Training: AdamW lr 1e-3, wd 0.05, batch 256, 60 epochs, 5 warmup epochs, cosine.
- Variants: baseline vs Block (S=4 sublayers → 6 blocks), seeds {0, 1, 2}.
- Metric: val top-1 accuracy (primary) and val loss, plus the same depth dynamics. The official test split is evaluated once at the end of each run and reported only as a confirmation (no tuning on it).
- Decision as in §6.2, with accuracy in place of loss (supported if the paired 95% CI of Δacc > 0).

**5b — Mini scaling check (group `scale-v1`).** The paper claims the gain is consistent across model sizes. We add two sizes around the main model and keep tokens = 1 epoch:
- XS: 12 layers, d=256, 4 heads, FFN 704.
- L: 16 layers, d=512, 8 heads, FFN 1376.
- LR per size is chosen on the baseline only, lr ∈ {1e-3, 2e-3}, seed 100.
- Then baseline vs Block-S4 at seeds {0, 1, 2} per size.
- The main size M (16×384) comes from `repro-v1`.
- Reported: Δval loss (Block − baseline) per size with paired 95% CI. Descriptive: is the gap shrinking or stable with size?

Order: 5b first (it extends the main claim), then 5a. Both obey the same deadline; jobs that cannot finish are skipped and logged, never cut short silently.

## 15. Exploratory follow-up (2026-11-19 ~18:55, written AFTER seeing the pilot results — NOT pre-registered)

**Observation (stage 3).** Pilot A (Block-S4 + low-rank input-dependent query, r=16) ended at val loss 4.472, versus 3.357 for Block-S4 at seed 0.
- The loss spiked at the end of warmup (6.0 → 7.9 between steps 100 and 200, grad-norm spikes up to 26) and never recovered.
- Its depth-attention weights collapsed to near one-hot: mean normalised entropy 0.33 vs 0.83 for Block-S4, and max weight ≈ 1.0 in most sublayers.
- Pilot B (recency bias b=2) trained stably but was worse (+0.107).
- Both pilots are worse, so by rule §13.4 idea A got the pre-registered full test (stage 4, unchanged).

**Hypothesis.** The input-dependent query makes depth logits unbounded per token. At the baseline-tuned LR, the softmax saturates early and routing locks in.

**Exploratory test (stage 6, group `explore-v1`, seeds {1, 2, 3}, paired with Block-S4 seeds {1, 2, 3}).** Runs only if budget remains after stage 5.
- A + logit soft-cap: r=16, logits ← 5·tanh(logits/5).
- A + reduced query LR: r=16, LR ×0.1 on q_down/q_up.
- Control: Block-S4 + soft-cap 5 without A, to isolate the effect of the cap.

These results are labelled exploratory in the report. The pre-registered verdict for idea A comes from stage 4 only.
New flags: `model.depth_logit_cap` and `train.query_lr_mult`. Defaults are off (tests show unchanged behaviour). They were added while stage 4 was running, so the `code_sha` changes from stage-4 job 8 onwards.

## 16. Amendment v0.4 (2026-11-20 04:35) — de-confounding idea C (pre-registered before any run)

The ViT result (§14, 5a: Block −2.31 pp accuracy) is confounded. Both models reach train loss ≈0.002 (memorisation regime), while the LM experiments are single-epoch (under-fitting regime). Two experiments separate "bidirectional / vision" from "over-fitting regime". GPUs 6 and 7, no time limit.

**C2 — ViT out of the memorisation regime** (same model, data split, LR, wd, batch and seeds {0, 1, 2}; baseline vs Block-S4):
- C2a (`vit-c2a`): mixup α=0.8 + CutMix α=1.0 (one per batch, 50/50) + label smoothing 0.1, 60 epochs.
- C2b (`vit-c2b`): original recipe, 15 epochs (stopped before memorisation).
- All runs also log clean-train accuracy on 5k training images, so the over-fitting gap is measured, not assumed.

**C3 — bidirectional masked LM on WikiText-103** (`mlm-v1`): the main LM setup (16×384, 1 epoch, 1,800 steps, same optimiser) with `model.causal=false`.
- Objective: BERT masking. 15% of tokens are selected; of those, 80% become [MASK] (id 50257, from the vocab padding), 10% a random token, 10% unchanged. Loss is computed on selected tokens only.
- Validation uses a fixed mask (seed 1234), so all runs are scored on identical positions.
- LR on the baseline only: {1e-3, 2e-3, 4e-3}, seed 100 (`mlm-lr`). Then baseline vs Block-S4 at seeds {0, 1, 2}.

**Decision rules.** Same as §6.2 / §14 (paired 95% t-CI over seeds; C2 on val accuracy, C3 on val masked-LM loss). Interpretation, fixed in advance:
- AttnRes **helps in C3 but not in C2** → the ViT drop is specific to vision / patch inputs.
- AttnRes **helps in C3 and the C2 gap closes or reverses** → the ViT drop was caused by the over-fitting regime.
- AttnRes **does not help in C3** → the benefit appears specific to causal LM in our setting.

## 17. Amendment v0.5 (2026-11-20 15:30) — session 3 plan (8×A100, 9 h), pre-registered before any session-3 run

**W1a — Test-split confirmation and rerun reproducibility (`repro-v1-rerun`).** The `repro-v1` runs saved no checkpoints, so the pre-registered one-time test evaluation (§4.1) could not be done on them. All 9 reproduction runs (3 variants × seeds 0–2) are re-executed with identical configs, `--final-test` and checkpoints saved (`/data/extra/weights/cisc8006`).
- Reported: the test loss/ppl, and the rerun-vs-original difference in val loss per run (a measure of GPU non-determinism).
- The reproduction verdicts (§6.2) stay based on `repro-v1`. The rerun verdicts are reported alongside.

**W1b — Paper ablations on Full AttnRes, CLM, seeds 0–2 (`paperabl-v1`).**
- (i) Input-independent mixing (`depth_kernel=static`): one learnable scalar per source, softmax-normalised, zero init. Paper: 1.749 vs 1.737.
- (ii) Sigmoid instead of softmax (`depth_kernel=sigmoid`): unnormalised gates σ(wᵀRMSNorm(v)). Paper: 1.741 vs 1.737.
- Compared paired with `full` from `repro-v1`. The paper's claim is supported if Δ > 0 with the 95% CI above 0.

**W1c → W2a — Improvement D: preventing depth-routing collapse outside causal LM.**
Motivation: routing collapse (normalised depth entropy ≈0.35 vs 0.83) in bidirectional MLM (§16) and with input-dependent queries (§15).
- Pilots on MLM (`mlm-pilot`), seeds {0, 1}, all Block-S4-bidir unless noted:
  - D1: lr 1e-3
  - D2: logit cap 5
  - D3: logit cap 2
  - D4: depth-query LR ×0.1
  - D5: static (input-independent) mixing
  - D6: Full-bidir
- **Selection rule:** the lowest mean val MLM loss over seeds {0, 1}. It must also be below Block-S4-bidir's mean over the same seeds (3.228). If none qualifies, there is no full test and the result is reported as negative.
- **Full test (`mlm-improve`)**: seeds {2, 3, 4} (disjoint from selection seeds), paired against both baseline-bidir and Block-S4-bidir; the missing seeds 3 and 4 of those are added.
  - Verdict vs baseline-bidir: supported if the 95% CI of Δ lies below 0.
  - Collapse repaired (descriptive): final depth entropy ≥ 0.6.
- **Transfer checks of the selected fix:**
  - CLM, seeds {1, 2, 3}, vs Block-S4 (`clm-check`): must not hurt, reported with CI.
  - ViT C2b recipe, seeds {0, 1, 2}, vs `vit-c2b` (`vit-d`).

**W1d → W2b — Scaling to XL (`scale-lr-XL`, `scale-v1-XL`).** 16 layers, d=768, 12 heads, FFN 2048 (≈113M non-embedding), 1 epoch of WikiText-103. LR on the baseline only from {1e-3, 2e-3}, seed 100; then baseline vs Block-S4 at seeds 0–2.

**W2c — Different corpus and 5× tokens (`fineweb-v1`).** FineWeb-Edu `sample/10BT` shard 000: 600M train tokens, plus 2.5M validation and 2.5M test tokens from disjoint documents (EOS after each document).
- Main model (16×384), 9,000 steps ≈ 590M tokens. LR 2e-3, transferred from WikiText-103 without a new sweep (a stated limitation).
- Baseline vs Block-S4, seeds 0–2. H1/H2 rules as in §6.2.

Budget: hard stop by watchdog at 2026-11-21 00:17. `scripts/stage8.py` applies the rules above automatically and writes each decision to `logs/` before the next wave starts.

## 18. Amendment v0.6 (2026-11-20 17:12) — wave 3, written after the W1c pilots and BEFORE any W2 result

Pilot outcome (rule §17 applied automatically, `logs/selected_fix_D.json`): D4 (depth-query LR ×0.1) was selected, MLM mean 2.506 over seeds {0, 1}. D5 (static mixing) reached 2.510, D3 (cap 2) 2.565, Block-S4-bidir 3.228.
Wave 3 uses GPUs as wave 2 frees them (`scripts/run_free.py`). All wave-3 MLM comparisons use seeds {2, 3, 4}, paired with `mlm-v1` and `mlm-improve`.
- **D4 hyperparameter ablation (`mlm-improve-abl`)**: depth-query LR multiplier ∈ {0.03, 0.3}.
- **D5 confirmation (`mlm-improve-d5`)**: static mixing. This is a secondary comparison: if D5 ≈ D4, the MLM gain does not need content-dependent depth weights.
- **D4 on ViT, other recipes (`vit-d60`, `vit-d2a`)**: 60-epoch original recipe and the C2a regularised recipe, seeds {0, 1, 2}, paired with `vit-v1` and `vit-c2a`.
- Verdicts as in §17 (paired 95% CI). No further selection happens on these results.

## 19. Amendment v0.7 (2026-11-21 19:10) — session 4 (GPUs 4–7, 5 h), pre-registered before any session-4 run

Session-3 results are known when this is written (see `results/TABLES.md`). The runs below tighten inconclusive comparisons and test the generality of improvement D. They do not re-select anything.
- **P1 (paper ablation, `paperabl-v1` + `repro-v1-s34`)**: Full-static and Full at seeds 3 and 4. The input-independent-mixing comparison is then judged on seeds 0–4 (was +0.031 [−0.001, +0.062] on 0–2).
- **P2 (cost of D4 on CLM, `clm-check` + `repro-v1-s45`)**: D4 and Block-S4 at seeds 4 and 5. The CLM check is then judged on seeds 1–5.
- **P3 (D4 at a larger size, `mlm-L`)**: bidirectional MLM at size L (16×512), lr 2e-3 (the L-size CLM LR, no new sweep), with baseline, Block-S4 and Block-S4 + D4 at seeds 0–2. Checkpoints are saved and the test split is evaluated at the end (`--final-test`).
  - Same verdict rule as §17. D4's multiplier stays 0.1 (fixed by the §17 selection).
- **P4 (if budget remains, `mlm-improve-test`)**: rerun of the M-size MLM confirmation (baseline, Block, D4; seeds 2–4) with `--final-test`, giving test-split numbers and rerun reproducibility for the MLM result.
Hard stop by `scripts/watchdog.sh` at 2026-11-22 00:05.
