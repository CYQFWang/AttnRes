# Attention Residuals at small scale: what the paper claims, and what we found

This report checks the main claims of *Attention Residuals* (Kimi Team, arXiv 2603.15031, `attnRes.pdf`) on
small dense language models. For each claim it gives what the paper says and on what evidence, what we expected to
see if the claim carries over to our setting, what we measured, and our verdict. The paper's systems material
(pipeline caching, two-phase inference, latency) is out of scope.

Companion documents: `TRACK_Q_VARIANTS.md` (our own modifications, evaluated against the same claims), `TRACK_Q.md`
(summary). Every number here is from the track's full training log (`results.md`, kept by the track owner; not part of this repository).

---

## 1. The idea

### 1.1 What a residual connection does across depth

A PreNorm Transformer updates one hidden state per token, layer by layer: `h_{l+1} = h_l + f_l(RMSNorm(h_l))`.
Unrolled, the input to layer `l` is the **unweighted sum** of the embedding and every earlier layer output:

    h_l = e + f_1 + f_2 + ... + f_{l-1}

The paper counts each attention and each MLP as a separate "layer". We call these *sublayers*, so a 28-layer
Transformer has 56 of them.

Sequence mixing (attention) and expert routing are learned and input-dependent. Mixing across *depth* is not:
every sublayer gets the same fixed-weight sum. The paper names three consequences (Section 2):

1. **No selective access.** An attention sublayer and an MLP sublayer see the same mixture, although they may
   want different ones.
2. **Irreversible loss.** Once an early output is summed into the stream, later layers cannot pull it back out.
3. **Output growth ("PreNorm dilution").** The sum grows as O(L). A late layer must write larger outputs to have
   any influence on it, and an early layer's share keeps shrinking.

### 1.2 Attention Residuals (AttnRes)

AttnRes replaces the fixed sum with softmax attention over earlier outputs. Each sublayer `l` has one learned
vector `w_l` (its *pseudo-query*, initialised to zero):

    alpha_{i->l} = softmax_i( w_l . RMSNorm(v_i) ),      h_l = sum_i alpha_{i->l} v_i

Here `v_0` is the token embedding and `v_i` (i >= 1) are earlier sublayer outputs. The sublayer reads
`RMSNorm(h_l)`. A final *readout* of the same form produces the state that goes to the LM head. The weights depend
on the token because the keys `RMSNorm(v_i)` do; the query does not. With all queries at zero, every source gets
equal weight and the model reduces to the plain residual (after the norm, a mean and a sum are the same).

* **Full AttnRes** attends over all sublayer outputs, so it keeps O(L) vectors per token.
* **Block AttnRes** groups the sublayers into N blocks. Inside a block, outputs are summed as usual. Across
  blocks, each sublayer attends over `[embedding, completed block sums..., current partial block sum]`. That is
  N + 1 sources instead of L. The paper uses N ≈ 8.

Vocabulary used below: a *source* is something that can be attended to (embedding, block sum, partial sum). A
*consumer* is an aggregator in front of a sublayer, or the readout. "Weight" means a softmax weight alpha.

---

## 2. Our setting

| | paper (scaling / ablation models) | ours |
|---|---|---|
| architecture | MoE, Kimi Linear; 48B model for the dynamics figures | dense, Qwen3-shaped, GQA, tied embedding |
| optimiser | Muon | AdamW (lr 5e-4 / 1e-3, wd 0.1, cosine to 10%, fp32 master weights) |
| data | in-house pre-training mix | cosmopedia-v2, SmolLM2 tokenizer, 4000 held-out documents for validation |
| depth | 24-34 sublayers (scaling), 54 (48B) | 22-90 sublayers |

| model | layers x width | non-emb. params | tokens | Block setting | runs |
|---|---|---|---|---|---|
| 0.6B | 28 x 1024 | 441M | 6.2B | 4 layers per block, 8 sources | baseline, Block, Full (1 seed each) |
| 0.15b "long" | 20 x 576 | 77M | 1.6B | 3 layers per block, 8 sources | baseline x3, Block x3, Full, one-block, ... |
| depth ladder "short" | 11 x 768 / 20 x 576 / 45 x 384 | 76-78M | 0.54B | 7-9 sources | 2-3 seeds per arm |

**How precise the numbers are.** Losses are validation cross-entropy in nats. Across seeds, the baseline's final
loss varies by sd 0.004, Block's by sd 0.013-0.016. Block is much more seed-sensitive (its seed order is fixed in
the first 500 steps, see `TRACK_Q_VARIANTS.md`). A difference below about 0.015 between two single runs is therefore not
a result. Comparisons at the same seed share the data order and the initial weights. Full AttnRes and some
mechanism arms have one seed, and we say so where it matters.

---

## R1. AttnRes lowers the loss throughout training

**The paper claims.** Table 2: Block beats the baseline by 0.020-0.026 nats at five model sizes, Full by
0.021-0.032. Fig. 4: Block matches a baseline trained with 1.25x the compute. Fig. 5a (48B): the AttnRes loss is
lower throughout training, "with the gap widening during the decay phase". Fig. 7: over 25 depth/width shapes at
a fixed budget, the gain is 0.019-0.063.

**What we expected.** Block below the baseline at every evaluation, with a final gap of at least 0.02 nats.
Block reaches the baseline's final loss with about 20% fewer steps. Our models are deeper and narrower than the
Table 2 models (d_model / layers is 29-37 for ours, 73-75 for theirs), and Fig. 7 says deep-narrow shapes gain
more, so the gap could be nearer 0.04.

**What we measured.**

![R1](../results/figures/qwen3/repro/repro_1_loss.png)

| | baseline | Block | gap |
|---|---|---|---|
| 0.6B, 6.2B tokens | 1.4272 | 1.3851 | 0.042 |
| 0.15b, 1.6B tokens, 3 seeds | 1.9152 ± 0.0038 | 1.8664 ± 0.0157 | 0.049 ± 0.009 (s.e.) |

* Block is lower at every evaluation: 24 of 24 at 0.6B, and 13 x 3 at 0.15b.
* Block reaches the baseline's final loss at step ~9300 of 11917, i.e. 1.28x fewer steps. Our cosine schedule
  makes this a rough figure, but it is in line with the paper's 1.25x.
* The gap is twice the size of Table 2's and falls inside the Fig. 7 cloud for our shape (right panel).
* **The gap does not widen late.** It is largest at the start (0.21 nats after 0.26B tokens), shrinks over the
  first ~40% of training, and then stays flat. The paper's widening happens in the decay phase of a
  warmup-stable-decay schedule, which we do not use.

**Verdict: reproduced.** The size of the gain matches Fig. 7 for our shape. The late widening is not reproduced
and is probably specific to the schedule. The timing matters later: the advantage is acquired early in training
(`TRACK_Q_VARIANTS.md`, routing warm-up).

---

## R2. Bounded hidden-state and output magnitudes

**The paper claims.** Fig. 5b (48B): in the baseline, output magnitude grows monotonically with depth (from ~0.1
to ~12). With Block AttnRes it stays below ~2 in a periodic pattern, because "selective aggregation at block
boundaries resets the accumulation". The paper presents this as AttnRes mitigating PreNorm dilution, its
headline motivation (1.1, point 3).

**What we expected.** Baseline: the RMS of the hidden state and of each sublayer's output rises monotonically,
at least 5x from first to last layer. Block: no upward trend, with a period equal to the block length (4 layers at
0.6B, 3 at 0.15b).

**What we measured.**

![R2](../results/figures/qwen3/repro/repro_2_magnitude.png)

| | baseline | Block | Full |
|---|---|---|---|
| hidden state RMS, first -> last layer (0.6B) | 1.2 -> 12.8, monotone | sawtooth 1-8, resets every 4 layers | |
| MLP output RMS (0.6B) | 0.32 -> 3.8 (12x) | 0.7-2.5, one spike of 4.4, no trend | 0.76 -> 2.05, slow rise |
| MLP output RMS (0.15b) | 0.3 -> 3.1 (11x) | 0.7-1.9, period 3 | 0.7-1.2, rising in the last 6 layers |
| growth inside one block, last / first MLP | | 1.4-3.3x (0.6B), 1.6-2.0x (0.15b) | |

The baseline grows exactly as described, and Block resets at every block boundary. Two things the paper's figure
does not show:

* **The growth survives inside each block.** Within a block, sublayers still add into a plain sum, so the last
  sublayer of a block writes 1.4-3.3x larger outputs than the first. "Bounded" really means a sawtooth.
* **Bounded magnitudes are not needed for a large part of the gain.** An AttnRes model with all layers in one
  block (sources: embedding and one running sum) grows like the baseline (hidden RMS 0.8 -> 8.6) and still beats
  it by 0.017 nats (green curve in the lower-left panel above; R4). `TRACK_Q_VARIANTS.md` goes further: models that recover all of Block's
  gain while keeping baseline-like growth.

**Verdict: reproduced as a description.** Block AttnRes does bound magnitudes, in a periodic way. Our data do not
support magnitude control as the *reason* for the loss gain.

---

## R3. More uniform gradients across depth

**The paper claims.** Fig. 5c (48B): the baseline has "disproportionately large gradients in the earliest layers"
(about 2.4e-5 falling to 0.05e-5, a 20-50x range). Block AttnRes is "substantially more uniform" (0.2-0.7e-5).
The quantity is called "each transformer block's gradient magnitude" and is not defined further.

**What we expected.** Baseline: the per-layer gradient falls by an order of magnitude with depth. Block: within
2-3x, with no trend. If the claim is about what the optimiser actually experiences, the same pattern should show
in the weight gradients and in the size of the updates.

**What we measured** (each curve divided by its mean over layers):

![R3](../results/figures/qwen3/repro/repro_3_gradients.png)

| max / min over layers | baseline | Block | Full |
|---|---|---|---|
| gradient w.r.t. hidden state, 0.6B | 7.2x, falling with depth | 3.8x, sawtooth | 1.8x |
| gradient w.r.t. hidden state, 0.15b | 7.3x | 3.3x | 4.1x |
| gradient norm of the layer's weights, 0.6B | 1.7x | 2.3x | |
| gradient norm of the layer's weights, 0.15b | 2.4x | 2.2x | 2.2x |
| AdamW update / weight, 0.6B | 1.26x | 1.08x | |
| AdamW update / weight, 0.15b | 1.21x | 1.11x | 1.12x |

* For the gradient with respect to the hidden state (the reading closest to the paper's figure), the claim holds
  with a smaller contrast: 7x vs 3-4x here, against 20-50x vs ~3x in the paper.
* For the weight gradients there is no uniformity advantage. Block's are slightly *less* uniform at 0.6B and
  rise with depth.
* The update each layer actually receives is flat across depth for every model. Adam normalises per-parameter
  scale, and so does the paper's Muon.

**Verdict: reproduced only for the hidden-state gradient.** Because the optimiser normalises update sizes, a more
uniform gradient *magnitude* cannot be what improves training here.

---

## R4. Block recovers most of Full's gain; block size

**The paper claims.** Table 2: Block recovers 69-96% of Full's gain over the baseline. Fig. 6 (16 layers, 32
sublayers): the gain as sublayers are grouped into 1, 2, 4, 8, 16 or 32 blocks is 0.009, 0.013, 0.018, 0.020,
0.020 and 0.029 nats. So a single block (embedding kept separate, plus the final readout) already gets 31% of
Full's gain.

**What we expected.** Full <= Block < baseline. Block with about 8 sources recovering 65-95% of Full's gain, and
one block recovering about 30%.

**What we measured.** At 0.15b (one seed of each granularity):

![R4](../results/figures/qwen3/repro/repro_4_granularity.png)

| 0.15b, seed 0 | val loss | gain over baseline | share of Full's gain |
|---|---|---|---|
| baseline | 1.9113 | | |
| one block | 1.8946 | 0.0167 | 31% |
| Block, 7 blocks | 1.8820 | 0.0293 | 54% |
| Full | 1.8575 | 0.0538 | 100% |

The other two Block seeds give 91% and 127% of this one Full run's gain. The Block-Full comparison is therefore
within seed noise at this scale. The one-block point lands exactly on the paper's 31%.

At 0.6B with the full budget (one seed each):

![R4 0.6B](../results/figures/qwen3/repro/repro_5_full_0.6b.png)

| 0.6B | val loss | gain over baseline | share of Full's gain |
|---|---|---|---|
| baseline | 1.4272 | | |
| Block (8 sources) | 1.3851 | 0.0421 | 94% |
| Full (57 sources) | 1.3824 | 0.0448 | 100% |

* Block recovers 94% of Full's gain, at the top of the paper's range.
* **Full starts behind Block.** For the first third of training (0.5-2.5B tokens) its gain is 0.010-0.016
  smaller than Block's. It overtakes at about 4B tokens. The paper does not show this. In the short 0.54B-token
  runs, Full is accordingly not reliably better than Block (one seed each: 0.019 worse at 11 layers, equal at 20).
* Full's hidden-state gradient is the most uniform of all models (1.8x), and its MLP outputs rise slowly with
  depth rather than in a sawtooth.

**Verdict: reproduced** (Full < Block < baseline, Block ≈ 94% of Full, one block ≈ 31%). The 0.003 Full-Block
margin at 0.6B is below seed noise, so the Full-Block ordering is suggestive only. The one-block result already
says that a large part of the gain needs no attention over many blocks.

---

## R5. What the learned depth-attention looks like

**The paper claims.** Fig. 8 and Section 5.4.2:
(a) *locality*: each layer attends most to its immediate predecessor, plus some off-diagonal "learned skip
connections";
(b) *specialisation*: the embedding keeps non-trivial weight throughout, especially before attention sublayers,
and MLP inputs are more sharply local;
(c) Block shows the same structure as Full.

**What we expected.** The same three features in the token-averaged weight maps. If the weights mean what the
text suggests, removing a source with large weight should cost loss roughly in proportion to its weight.

**What we measured.** Weight maps of the 0.6B Block model. On the left is the softmax weight, the quantity the
paper plots. On the right is the *contribution share*, weight x RMS of the source, i.e. how much of the mixed
vector actually comes from that source.

![R5a](../results/figures/qwen3/0.6b/alpha_maps_block.png)

* (a) Locality: **reproduced.** Mid-depth consumers put 40-65% of their weight on the current block.
* (c) Block and Full show the same structure: **reproduced.**
* (b) MLP inputs sharper than attention inputs: **weak.** Entropies agree within 0.05 nats except in the last
  block.
* (b) Embedding persistence: **reproduced as a picture, refuted as a function.** The embedding gets 15-57% of the
  weight at almost every consumer (left), but its RMS is 0.035 against 2-8 for block sums, so it supplies under 1%
  of the mixed vector beyond block 1 (right). Deleting it from all 49 consumers after block 1 *and* from the
  readout costs 0.0014 nats. The weight is unconstrained: the next operation is a normalisation, and a near-zero
  source's logit gets almost no gradient. Weight maps are therefore not evidence of use.

Since weights can mislead, we tested what each source *does* by removing it (zero training, on trained
checkpoints, held-out data):

![R5b](../results/figures/qwen3/insight/early_channel.png)

* **Long-range reading is almost entirely one source: block 1**, the output of the first 3-4 layers. Removing it
  from every consumer two or more blocks downstream costs 1.0 nats (0.6B) and 1.7 nats (0.15b). Doing the same for
  any of blocks 2-5 costs 0.04-0.16 (right).
* **The readers are typed** (left, middle). Mid-depth MLPs and late attention sublayers depend on block 1;
  mid-depth attention and late MLPs hardly do. The baseline's late attention barely uses the same content
  (0.02-0.04 nats when it is subtracted), because by then it is a small part of a stream that has grown tenfold.
  This is the paper's "irreversible loss" in action, and AttnRes undoes it.
* With separate routing for queries and for keys/values (`TRACK_Q_VARIANTS.md`), late layers give block 1 a key/value
  weight of 0.25-0.35 but a query weight of 0.02-0.04. **Late attention matches deep queries against shallow keys
  and values.**
* Making routing input-independent after training (replacing per-token weights by their mean) costs 0.83 nats
  overall. The cost is concentrated in the first block's MLP inputs and in the last layers and the readout. Most
  mid-depth consumers could be made static for under 0.005 each.

**Verdict.** The pictures are reproduced. The "embedding persistence" interpretation does not survive a removal
test. The "learned skip connections" are real and are essentially **one** skip, from the first block to typed
readers. These findings are the starting point of `TRACK_Q_VARIANTS.md`.

---

## R6. Component ablations (Table 4)

**The paper claims** (16-layer model; baseline 1.766, Full 1.737):
* an input-dependent query, computed from the current hidden state, *improves* on Full (1.731);
* input-independent mixing (learned static weights, no softmax over content) keeps only part of the gain (1.749).
  The related DenseFormer has no gain at all (1.767);
* a sliding window over the embedding plus the last 8 sublayer outputs is close to the baseline (1.764).

The paper reads this as: content-dependent selection matters, and selective access to *distant* layers matters
more than access to many nearby ones.

**What we expected.** Each variant applied to the unmodified AttnRes model, with the same sign and roughly the
same relative size at 20 layers.

**What we measured** (20 layers, short runs; each variant's gain as a fraction of its parent model's gain: Full
for the paper, Block for us).

![R6](../results/figures/qwen3/story/r6_ablations.png)

| variant | ours | paper |
|---|---|---|
| input-dependent query | 95% (1 seed, inside Block's seed range) | 121% |
| input-independent mixing | 48% (2 seeds) | 59% |
| sliding window (embedding + last 8 sublayers) | **0.42 nats worse than the baseline** (1 seed) | 7% |

* Our first attempt at the input-dependent query collapsed (softmax saturated at every consumer). The cause was
  a scaling bug in our implementation, not the idea: a d x d projection moves logits ~d times faster per step
  than a single vector. Scaled by 1/d, it trains normally.
* Input-independent mixing loses about half of the gain, as in the paper.
* The sliding window trains smoothly (no spikes) but is worse from the first evaluation on. Its learned weights
  show sublayers turning into carriers (MLP output RMS 10.6 at layer 8, one dead MLP at layer 14). Our candidate
  explanation follows from R5: the window drops block 1 after the first few layers, and that is the one source the
  model cannot do without. A plain residual still carries block 1 inside its sum; a window removes it completely.

**Verdict: static mixing reproduced. Input-dependent query consistent but unresolved (one seed, effect smaller
than Block's seed spread). Sliding window not reproduced** (one seed; the paper may define the window
differently). The sign of the window result does support the paper's own reading that access to distant layers
is what matters.

---

## R7. The gain grows with depth, and AttnRes favours deeper models

**The paper claims.** Fig. 7: at fixed parameters and compute, the baseline's best shape is d_model / layers ≈ 60,
AttnRes's is ≈ 45. AttnRes gains most for the deepest, narrowest shapes, i.e. it makes depth more usable.

**What we expected.** At equal non-embedding parameters, the Block-baseline gap grows as layers are added.

**What we measured** (11 x 768, 20 x 576, 45 x 384; 76-78M non-embedding parameters; 0.54B tokens; 2-3 seeds):

![R7](../results/figures/qwen3/story/r7_depth.png)

| | 11 layers | 20 layers | 45 layers |
|---|---|---|---|
| baseline | 2.2342 | 2.2550 | 2.3342 |
| Block | 2.1799 | 2.1877 | 2.2370 |
| gain | 0.054 | 0.067 | 0.097 |

* The gain grows steadily with depth: 0.054, 0.067, 0.097.
* Going from 11 to 45 layers costs the baseline 0.100 nats and Block 0.057, so AttnRes roughly halves the price of
  depth.
* In this short-training regime both models still prefer the shallow-wide shape, so we do not see the *optimum*
  move, only the penalty for depth shrink.

**Verdict: reproduced** (gain grows with depth). The shift of the optimum is not observed at this budget.
`TRACK_Q_VARIANTS.md` identifies which part of the mechanism is responsible for the depth dependence.

---

## Not attempted

Downstream benchmarks (our models are too small), training and inference overhead (out of scope; for the record,
our simple implementation ran Block 9-17% slower than the baseline and Full at half Block's speed), sigmoid
instead of softmax, removing the key norm, multi-head depth attention, mHC and DenseFormer baselines.

---

## Summary

| claim | verdict | what it adds |
|---|---|---|
| R1 lower loss throughout | **reproduced**: 0.042 (0.6B), 0.049 (0.15b) | gap set early, no late widening under cosine |
| R2 bounded magnitudes | **reproduced as description** | sawtooth inside blocks; a one-block model keeps baseline-like growth and still gains 0.017 |
| R3 uniform gradients | **partly**: hidden-state gradient only | weight gradients no more uniform; update sizes flat for all models |
| R4 Block ≈ Full; block size | **reproduced**: 94% at 0.6B; one block = 31% | Full lags Block for the first third of training |
| R5 learned patterns | **pictures reproduced; embedding persistence refuted as function** | long-range reading is one early channel read by typed readers |
| R6 component ablations | static mixing reproduced; input-dependent query consistent; sliding window not reproduced | window fails by dropping the early channel |
| R7 gain grows with depth | **reproduced**: 0.054 / 0.067 / 0.097 | optimum shift not visible at this budget |

**Overall.** The empirical claims hold at small scale: lower loss, a gain that grows with depth, Block close to
Full, and content-dependent weights beating static ones. The paper's *explanation* holds less well. Bounded
magnitudes and uniform gradients come with Block AttnRes but are not needed for its gain, and the weight maps
overstate what is used. What the model actually relies on is narrower: per-token gating at the bottom and the
top of the network, plus one persistent early channel that a few typed readers consult at every depth.
