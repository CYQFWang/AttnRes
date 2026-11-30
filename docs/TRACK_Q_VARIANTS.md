# Our variants: an early channel instead of attention over all blocks

---

## 1. Background: what the reproduction says AttnRes actually does

The paper motivates AttnRes with PreNorm dilution (growing magnitudes) and offers a general mechanism (every
sublayer attends over every earlier block). The reproduction supports the gain and its growth with depth, but
points to a much narrower mechanism. Five findings motivate the designs below.

**B1. Weight is not use.** Softmax weights in the maps can be large for sources that contribute nothing: the
embedding gets 15-57% of the weight but under 1% of the mixed vector, and removing it beyond block 1 costs 0.0014
nats (R5). Designs must therefore be motivated by *removal* experiments, not by weight maps.

**B2. Long-range reading is one early channel, read by typed readers.** Removing block 1 (the first 3-4 layers'
output) from everything two or more blocks downstream costs 1.0-1.7 nats; any other block costs 0.04-0.16 (R5).
The readers are mid-depth MLPs and late attention, and late attention uses block 1 through its **keys and
values**, not its queries. The baseline also carries block 1 in its sum, but by the late layers it is a small part
of a stream that has grown tenfold, and late attention barely uses it (0.02-0.04 nats). This is the paper's
"irreversible loss" and "dilution" argument made concrete: what is lost is specifically the early channel.

![early channel](../results/figures/qwen3/insight/early_channel.png)

**B3. A large part of the gain needs no attention over many blocks.** A one-block AttnRes model (sources: the
embedding and one running sum) gets 31% of Full's gain (R4; the paper's Fig. 6 has the same point). In the 0.6B
Block model, making the routing input-independent hurts mostly at the two ends of the network: block 1's MLP
inputs (a per-token gate between raw token identity and the first attention outputs) and the last layers plus
readout (a per-token choice of which depth to predict from). Most mid-depth consumers could be made static for
under 0.005 nats each (Appendix B).

**B4. Magnitude control and gradient uniformity are by-products.** The one-block model keeps baseline-like
magnitude growth and still gains; the optimiser's per-layer update size is flat for every model (R2, R3).

**B5. Depth.** The gain grows with depth (0.054 / 0.067 / 0.097 at 11 / 20 / 45 layers, R7), while Block's source
count also grows with depth (7 / 8 / 9 sources at our block sizes; Full's grows linearly). If the depth-dependent
part of the gain is B2's channel, which a plain stream dilutes roughly as 1/depth, then a **constant-size**
mechanism should keep pace with Block at every depth.

**Working account.** At this scale, AttnRes is (a) a per-token gate on token identity in the first layers, (b) a
persistent early channel consulted by typed readers at any depth, and (c) a multi-depth readout. General
attention over all intermediate blocks should be largely unnecessary.

Our first round of designs (hierarchical blocks, scaled embedding, value normalisation, low-rank queries,
non-uniform blocks) was built from weight maps and magnitude curves rather than from these interventions, and none
of them beat Block. That round is reviewed in Appendix A; the account above came out of its failure.

---

## 2. The designs

Notation: `e` embedding, `c` the output of block 1 (the same first block as the Block model at each depth: 2 of
11 layers, 3 of 20, 4 of 28, 6 of 45), `s` the plain running residual sum of everything after block 1. Section
2.1 shows exactly how a forward pass runs in each model. Sections V1-V5 describe what each variant is meant to
test.

### 2.1 How a forward pass runs

**The one thing that differs between models.** In every model here, a Transformer layer is two sublayers
(attention, then MLP). Each sublayer takes one vector per token, normalises it, transforms it, and produces an
output vector. The models differ only in **which vector each sublayer reads**:

* *baseline*: the sum of the embedding and every earlier output;
* *Block AttnRes*: a learned, per-token weighted average of the embedding, the completed block sums and the current
  partial block;
* *V1 / V2*: a learned, per-token weighted average of exactly three vectors `[e, c, s]`;
* *V3 / V4*: the baseline's sum, except that one kind of reader (keys/values, or MLPs) gets V1's three-vector average.

The attention and MLP sublayers themselves are unchanged Qwen3 sublayers. Depth mixing works on each token
separately, so tokens interact only inside causal self-attention, exactly as in the baseline.

**Building block: the depth mix.** This is the single operation all AttnRes-style models share.

```python
def depth_mix(w, sources):
    """w: [D] learned "pseudo-query" of one reader (initialised to zero).
    sources: list of N tensors, each [B, T, D] (one D-vector per token).
    Returns [B, T, D]: for every token, a softmax-weighted average of its N source vectors."""
    scores = torch.stack([rms_norm(v) @ w for v in sources])            # [N, B, T]: one score per source per token
    alpha = scores.softmax(dim=0)                                        # weights over the N sources, sum to 1
    return sum(alpha[i][..., None] * sources[i] for i in range(len(sources)))   # values are NOT normalised
```

Since `w` starts at zero, all scores start equal, and the mix is the plain average of the sources. The sublayer
normalises its input next, and the average of the sources normalises to the same vector as their sum. So **at
step 0 every model below computes exactly the baseline**; they differ only in what they can learn. The test suite
checks this.

**The full forward pass.** One function covers all six models. `S` is the number of sublayers per block, the same
for Block and V1-V4 (8 = 4 layers at 0.6B, 6 = 3 layers at 20 layers).

```python
def forward(token_ids, P, variant, L, S):
    """token_ids [B, T] -> logits [B, T, vocab]. P = parameters, L = layers (2L sublayers)."""
    e = P.embed[token_ids]                    # [B, T, D] token embedding

    blocks = []                               # finished sources, in order: [e, b_1, b_2, ...]
    partial = e                               # running sum of the block being built (starts as the embedding)

    for j in range(2 * L):                    # sublayer j: even j = attention of layer j//2, odd j = its MLP
        # 1. Decide what this sublayer reads (the only model-specific step).
        if j % 2 == 0:                                            # attention sublayer
            q_in = read(variant, "q", P.router[j], blocks, partial)
            kv_in = read(variant, "kv", P.router[j], blocks, partial)
            out = attention(q_in, kv_in, P.layer[j // 2])
        else:                                                     # MLP sublayer
            x_in = read(variant, "mlp", P.router[j], blocks, partial)
            out = P.layer[j // 2].mlp(rms_norm(x_in))

        # 2. Bookkeeping: every S sublayers the current block is finished and becomes a fixed source.
        if j % S == 0:                        # (at j = 0 the "finished block" is the embedding itself)
            blocks.append(partial)
            partial = None
        partial = out if partial is None else partial + out

    # 3. Readout: the vector sent to the LM head.
    sources = blocks + [partial]              # [e, b_1, ..., b_last]
    if variant in ("block", "v1", "v2"):
        y = depth_mix(P.w_final, sources)     # AttnRes readout over all blocks
    else:                                     # baseline, V3, V4
        y = sum(sources)                      # = e + all outputs = ordinary final hidden state
    return rms_norm(y) @ P.embed.T            # tied LM head


def read(variant, role, w, blocks, partial):
    """The input of one reader. role: "q" (attention queries), "kv" (attention keys and values) or "mlp"."""
    sources = blocks + [partial]              # [e, b_1, ..., b_k, current partial block]
    stream = sum(sources)                     # = e + every output so far = the baseline's hidden state

    channel_ready = len(blocks) >= 2          # e and block 1 are both finished
    if channel_ready:
        e, c = blocks[0], blocks[1]
        s = sum(blocks[2:]) + partial         # everything after block 1, folded back into one plain sum
        three = [e, c, s]
    else:
        three = sources                       # inside block 1: [e, partial], same as Block AttnRes

    if variant == "baseline":
        return stream
    if variant == "block":                    # one router per sublayer; queries and keys/values share it
        return depth_mix(w.attn if role in ("q", "kv") else w.mlp, sources)
    if variant == "v1":                       # like Block, but only 3 sources: [e, c, s]
        return depth_mix(w.attn if role in ("q", "kv") else w.mlp, three)
    if variant == "v2":                       # V1 + separate routers for queries and for keys/values
        return depth_mix({"q": w.q, "kv": w.kv, "mlp": w.mlp}[role], three)
    if variant == "v3":                       # baseline, except keys/values read the 3-source mix
        return depth_mix(w.kv, three) if role == "kv" and channel_ready else stream
    if variant == "v4":                       # baseline, except MLPs read the 3-source mix
        return depth_mix(w.mlp, three) if role == "mlp" and channel_ready else stream


def attention(q_in, kv_in, p):
    """Ordinary causal multi-head attention (Qwen3, GQA, RoPE). The only change: queries and keys/values may come
    from different input vectors. In the baseline, Block and V1, q_in and kv_in are the same tensor."""
    q = p.Wq @ rms_norm(q_in)                                     # [B, T, heads, head_dim]
    k, v = p.Wk @ rms_norm(kv_in), p.Wv @ rms_norm(kv_in)         # V2/V3 use a separate norm for kv_in
    return p.Wo @ causal_attention(rope(q), rope(k), v)           # the only place where tokens interact
```

**Worked trace.** A 6-layer model (12 sublayers) with blocks of 4 sublayers. `a_i` and `m_i` are the outputs of
layer i's attention and MLP; `b_1 = a_0+m_0+a_1+m_1`, `b_2 = a_2+m_2+a_3+m_3`. For each sublayer, the table lists
what it reads.

| sublayer | baseline reads the sum of | Block mixes | V1 / V2 mix |
|---|---|---|---|
| layer 0 attention | `e` | `[e]` | `[e]` |
| layer 0 MLP | `e, a_0` | `[e, a_0]` | `[e, a_0]` |
| layer 1 attention / MLP | `e`, outputs so far | `[e, partial]` | `[e, partial]` |
| layer 2 attention | `e, b_1` | `[e, b_1]` | `[e, b_1]` |
| layer 2 MLP | `e, b_1, a_2` | `[e, b_1, a_2]` | `[e, c=b_1, s=a_2]` |
| layer 3 attention / MLP | ... | `[e, b_1, partial]` | `[e, c, s=partial]` |
| layer 4 attention | `e, b_1, b_2` | `[e, b_1, b_2]` | `[e, c, s=b_2]` |
| layer 4 MLP | `e, b_1, b_2, a_4` | `[e, b_1, b_2, a_4]` | `[e, c, s=b_2+a_4]` |
| layer 5 MLP | ... | `[e, b_1, b_2, a_4+m_4+a_5]` | `[e, c, s=b_2+a_4+m_4+a_5]` |
| readout | sum of everything | `[e, b_1, b_2, b_3]` | `[e, b_1, b_2, b_3]` (same as Block) |

Things to notice:
* Inside block 1, Block and V1/V2 are identical: a per-token choice between raw token identity `e` and the first
  outputs (the "input gate" of B3).
* From the third block on, Block keeps adding a source per block (N + 1 sources, growing with depth). V1/V2 fold
  every block after the first back into one plain sum `s`, so a sublayer always sees **3 vectors at any depth**:
  the embedding, the early channel `c`, and everything else.
* V1/V2's body is therefore a plain residual stream (`s`) plus a learned, per-token way to read `c` and `e` next to
  it. This is why V1/V2 keep baseline-like magnitude growth in section 3: nothing resets `s`.
* V2 differs from V1 only in the attention sublayer. Its queries and its keys/values each get their own `[e, c, s]`
  mix, so late attention can query with the deep state `s` while matching against keys and values built from `c`.
* V3 and V4 change a single reader and have no AttnRes readout, so they isolate one mechanism on top of the
  baseline.
* The KV cache works unchanged: keys and values are still computed once per token.

**Learned parameters added on top of the baseline** (D = width, L = layers): Block and V1 have 2L + 1 vectors of
size D (one per sublayer plus the readout, each with a key-norm gain). V2 adds L more for the key/value routers and
L key/value norms. V3 has about L vectors (key/value routers after block 1), V4 about L (MLP routers). At 0.6B,
V2 adds about 0.2M parameters to 441M.

**V5 (routing warm-up)** changes only the training loop. The model is Block AttnRes.

```python
for step in range(total_steps):
    loss = model(batch).loss
    loss.backward()
    if step < freeze_steps:                   # every pseudo-query w stays at zero -> uniform weights,
        for w in routing_params(model):       # i.e. the model is exactly the baseline during these steps
            w.grad = None
    optimizer.step(); optimizer.zero_grad()
```

### V1. Early-channel residual (3 sources)

Every sublayer after block 1 reads a per-token softmax mix of exactly three sources:

    h_l = softmax(w_l . [RMSNorm(e), RMSNorm(c), RMSNorm(s)]) . [e, c, s]

Inside block 1 the model is the same as Block AttnRes (the per-token gate of B3a). The readout keeps Block-style
attention over uniform blocks (B3c). The body's cost is three sources at any depth.

* *Motivation:* B2 and B3; B5 for why it should scale.
* *Prediction (written before the runs):* at least 80% of Block's gain at 20 layers, and not less at 45 layers.
* *Kill:* below 50% with 3 seeds. That would mean mid-depth blocks do real work after retraining, even though
  the trained Block model barely reads them over long distances.

### V2. Early channel + separate query and key/value routers (our main design)

As V1, but each attention sublayer has two routers: one mix feeds the queries, another feeds the keys and values.
MLPs keep one router.

    q = W_q RMSNorm(h_l^Q),    k, v = W_k, W_v RMSNorm(h_l^KV)

* *Motivation:* B2 says late attention reads the early channel through keys/values only. A single shared mix forces
  the query to take the same early content, so the model has to compromise. In the first round, separate routers on
  top of Block were the only arm that came close (-0.009 / -0.017 vs Block, 2 seeds).
* *Prediction:* V2 >= V1.
* *Cost:* one extra d-vector and one extra weighted sum per attention sublayer. The KV cache is unchanged because
  the mixes are per token.

### V3, V4. One reader at a time (mechanism isolation)

On a **plain baseline** (no AttnRes readout), give the early channel to one reader type only:
* V3: only the keys/values of the attention sublayers after block 1 read `softmax(...)[e, c, s]`;
  queries and MLPs read the plain stream;
* V4: only the MLPs read the mix.

Reference arms: readout-only (plain body, AttnRes readout) and one-block.
* *Prediction:* V3 and V4 each recover at least 25% of Block's gain.
* *Kill:* both within noise of the baseline, which would make the typed structure a by-product rather than a cause.

### V5. Routing warm-up (a probe, not a product)

Block AttnRes with all queries frozen at zero (exactly the baseline) for the first 200 or 500 of 2061 steps, then
released.
* *Motivation:* Block's seed order (seed 0 worst, seed 2 best) is fixed by step 500 and never changes, whereas the
  baseline's seeds converge. If early routing commitments cause this, delaying them should reduce the seed spread.
* *Prediction:* seed sd falls towards the baseline's, with the mean no worse.

---

## 3. Evaluation against the paper's claims

Short runs (0.54B tokens) at three depths with equal non-embedding parameters (76-78M); 3 seeds at 20 layers and
2 at 11 and 45; one 0.6B confirmation run at the full 6.2B-token budget. "Share of Block's gain" is the gain over
the baseline at the same seed divided by Block's gain.

### R1 analogue: lower loss throughout training

![gain by depth](../results/figures/qwen3/r2/gain_by_depth.png)

| final val loss | 11 x 768 | 20 x 576 | 45 x 384 |
|---|---|---|---|
| baseline | 2.2342 | 2.2550 | 2.3342 |
| one block | 2.2047 | 2.2163 | 2.2792 |
| V1 early channel (3 sources) | 2.1878 | 2.1960 | 2.2366 |
| **V2 channel + Q/KV routers (3 sources)** | **2.1751** | **2.1819** | **2.2285** |
| Block (7 / 8 / 9 sources) | 2.1799 | 2.1877 | 2.2370 |
| Full (one seed) | 2.1967 | 2.1869 | |

| gain over baseline (share of Block's) | 11 layers | 20 layers | 45 layers |
|---|---|---|---|
| V1 | 0.046 (86%) | 0.059 (88%) | 0.098 (101%) |
| V2 | 0.059 (109%) | 0.073 (109%) | 0.106 (109%) |
| Block | 0.054 | 0.067 | 0.097 |

* **V1 passes** its pre-set test: 86-101% of Block's gain, with the share *rising* with depth.
* **V2 beats Block at every depth.** Paired over all 7 seed pairs it is 0.0063 lower (sd 0.0056), lower in 6 of 7
  pairs, p = 0.025. Against V1 it is lower in 7 of 7 (0.012, p = 0.001). The margin is small, about half of
  Block's seed sd, which is why the comparison is made at matched seeds.

At 0.6B with the full budget (one seed each; same configuration and seed as the reproduction runs):

![0.6B](../results/figures/qwen3/r2/confirm_0.6b.png)

| 0.6B | final val loss | gain | share of Block's gain | sources per sublayer |
|---|---|---|---|---|
| baseline | 1.4272 | | | 1 |
| Block | 1.3851 | 0.042 | 100% | 8 |
| Full | 1.3824 | 0.045 | 106% | up to 57 |
| **V2** | **1.3822** | 0.045 | 107% | 3 |

* V2 is below Block at all 24 evaluations. The difference shrinks from 0.008 early in training to 0.003 at the end.
* The 107% matches the small-scale 109%, so the design transfers to 0.6B.
* With one seed per model, the final 0.003 is below Block's seed spread. "Beats Block at 0.6B" is **not
  established**; "matches Block and Full with 3 sources instead of 8 or 57" is.

**Verdict: R1 holds for V2, with a constant 3 sources.** V2 is the best design in this study.

### R7 analogue: which part of the gain grows with depth

The paper shows that the total gain grows with depth. Comparing models one rung apart shows which part does:

| added on top of the previous rung | 11 layers | 20 layers | 45 layers |
|---|---|---|---|
| one block over baseline (bottom gate + readout) | 0.030 | 0.039 | 0.055 |
| early channel over one block (V1) | 0.017 | 0.020 | **0.043** |
| everything else Block adds over V1 | 0.008 | 0.008 | 0.000 |

**The depth-sensitive part is the early channel.** Its contribution grows 2.5x from 11 to 45 layers, while
attention over the remaining blocks adds nothing at 45 layers. This is consistent with B5: the deeper the plain
stream, the more it dilutes the early channel, and the more a dedicated path to it is worth. Block's growing
number of sources is not what makes it scale with depth.

### R4 analogue: how much granularity is needed

Granularity in the paper runs from one block (2 sources) to Full (L sources). Our variants are a different point
on that line: 3 sources, chosen by function rather than by position.

| 0.6B | sources | share of Full's gain |
|---|---|---|
| one block (0.15b; paper Fig. 6) | 2 | 31% |
| Block | 8 | 94% |
| V2 | 3 | 100% |
| Full | 57 | 100% |

At this scale, choosing the right source matters more than the number of sources. V2 also avoids Full's early
lag (`results/figures/qwen3/repro/repro_5_full_0.6b.png`: V2's gain over the baseline is above both Block's and Full's throughout
the first 4B tokens).

### R2 and R3 analogues: magnitudes and gradients

![profiles](../results/figures/qwen3/story/var_profiles.png)

| | MLP output growth through the stream* | hidden-state gradient, max/min over layers |
|---|---|---|
| 0.6B baseline | 5.1x (layers 4-23) | 7.2x |
| 0.6B Block | sawtooth, no trend | 3.8x |
| 0.6B Full | 2.1x | 1.8x |
| 0.6B V2 | **7.1x** (layers 4-23) | **6.1x** |
| 45 layers: baseline / Block / V1 / V2 | 3.9x / sawtooth / 3.8x / 3.9x (layers 6-35) | 4.4x / 3.6x / 4.6x / 4.5x |
| 20 layers: baseline / V1 / V2 | 4.9x / 3.1x / 2.7x (layers 3-17) | 4.8x / 3.7x / 2.9x |

\*Measured from the first layer after block 1 to the peak before the late drop. Endpoint ratios (first vs last layer, as quoted
in `results.md` section 5) hide this growth because outputs drop in the last block; see below.

* **V2 does not have bounded magnitudes.** After block 1 its body is a plain residual stream, and its MLP outputs
  grow through it as much as the baseline's do. At 0.6B they grow more.
* **Its gradient profile is baseline-like**: falling with depth, 6.1x at 0.6B against the baseline's 7.2x and
  Block's 3.8x.
* Yet V2 has the largest loss gain of all our models. **This separates the paper's two diagnostic properties from
  its gain.** Bounded magnitudes and uniform hidden-state gradients come with resetting the stream at block
  boundaries; the loss gain comes with keeping the early channel readable.
* One detail fits the paper's "output growth" mechanism (layers write larger outputs to gain influence over a
  growing sum). Near the top, at a block boundary, V1's and V2's MLP outputs drop sharply: 2.14 -> 0.93 at
  layer 24 of 28 (0.6B, start of the last block), 0.46 -> 0.24 at layer 36 of 45 (start of the second-to-last
  block). These late blocks are read mainly by the readout, where each block is a separate source. A plausible
  reading is that once a sublayer's main consumer reads its block on its own rather than through the long sum,
  it stops shouting. *(Interpretation; not tested by intervention. At 20 layers there is no drop.)*

### R5 analogue: what the learned routing looks like

Token-mean weights of the 0.6B V2 model on the three sources, per router:

![routing](../results/figures/qwen3/story/var_routing.png)

* **Query router:** weight on the early channel 0.00-0.08 at every layer.
* **Key/value router:** 0.04-0.09 up to layer 15, then rising to 0.60 in the last layers. The last layers' keys
  and values come mostly from the first four layers' output.
* **MLP router:** 0.07-0.25, rising slowly with depth.
* This is the typed structure of B2, now learned from scratch with a router that could have chosen otherwise:
  **deep queries against shallow keys and values.**
* The embedding again receives 20-45% of the weight everywhere. As in R5, it is a near-zero-norm source under a
  normalisation, so this weight should not be read as use (we did not repeat the removal test on this model).

### R6 analogue: which reader carries the gain (20 layers, 3 seeds)

| arm, on a plain baseline | val loss | sd | share of Block's gain |
|---|---|---|---|
| V3: keys/values read the channel | 2.2288 | 0.0035 | **39%** (37% at 45 layers) |
| readout only | 2.2375 | 0.0038 | 26% |
| V4: MLPs read the channel | 2.2481 | 0.0009 | 10% |

* Keys/values alone recover 39% of Block's gain at 20 layers and 37% at 45 layers, from one extra mix per
  attention sublayer and no AttnRes readout. Prediction (>= 25%) met.
* MLPs alone recover only 10%. Prediction failed, although the intervention on the trained Block model showed
  mid-depth MLPs depending on block 1 (B2). *Dependence in a trained model does not mean benefit when the same path
  is trained from scratch*: a removal test shows what a model has come to rely on, not what helps it learn.
* In the paper's terms, this refines "selective access": the access that pays is the one given to attention keys
  and values.

### Training dynamics: when the gain is acquired (V5)

![warm-up](../results/figures/qwen3/story/var_warmup.png)

| routing frozen for | val loss | seed sd | share of Block's gain |
|---|---|---|---|
| 0 steps (Block) | 2.1877 | 0.0125 | 100% |
| 200 steps (10% of the run) | 2.1980 | 0.0062 | 85% |
| 500 steps (24%) | 2.2227 | 0.0052 | 48% |
| baseline | 2.2550 | 0.0026 | 0% |

* The prediction was half right. The seed spread halves and Block's fixed seed order disappears, but the mean
  gets **worse**.
* **The finding is the cost.** With routing frozen for the first quarter of training, half of the gain is lost,
  even though routing then has three quarters of the run to catch up. After release, the gap to the baseline grows
  for ~500 steps and then stays flat (orange curve). This matches the shape of the 0.6B gap in R1 (set early, flat
  afterwards) and suggests that AttnRes's advantage is a **different early-training trajectory**, not a capacity
  difference that later training can reach.
* Practical consequence: depth routing should not be added late or warmed up. Fine-tuning a pretrained baseline
  into AttnRes would need evidence that this loss can be recovered.

---

## 4. Scorecard

| claim (reproduction label) | Block AttnRes (paper's design) | V2: early channel + Q/KV routers (ours) |
|---|---|---|
| R1 lower loss | 0.042 (0.6B); 0.054-0.097 (short) | 0.045 (0.6B); 0.059-0.106 (short); beats Block 6/7 pairs, p = 0.025 |
| R7 gain grows with depth | yes | yes, at a constant 3 sources; the channel is the depth-sensitive part |
| R4 close to Full | 94% of Full (0.6B) | 100% of Full (0.6B) with 3 sources; no early lag |
| R2 bounded magnitudes | yes (sawtooth) | **no**: baseline-like growth through the stream |
| R3 uniform gradients | hidden-state gradient only (3.8x) | **no** (6.1x, baseline-like) |
| R5 learned patterns | locality + weak skips; embedding weight non-functional | deep queries, shallow keys/values (K/V weight 0.60 on block 1 in the last layer) |
| cost per sublayer | grows with depth (N + 1 sources) | constant (3 sources) |
| seed sensitivity (20 layers) | sd 0.0125 | sd 0.0094 |

| design | prediction | outcome |
|---|---|---|
| V1 early channel | >= 80% of Block at 20 and 45 layers | **passed**: 88%, 101% |
| V2 + Q/KV routers | >= V1 | **passed**: beats V1 7/7, Block 6/7 |
| V3 keys/values only | >= 25% | **passed**: 39%, 37% |
| V4 MLPs only | >= 25% | **failed**: 10% |
| V5 warm-up | sd falls, mean no worse | sd halves, mean worse: the gain is acquired early |

## 5. Limits and open questions

* Model sizes are 77M-441M non-embedding parameters; budgets reach 6.2B tokens. Whether the account holds where
  the paper operates (MoE, Muon, 1T+ tokens, warmup-stable-decay) is untested.
* The 0.6B comparisons are one seed per model. The V2-Block margin there (0.003) is below seed noise.
* "Block 1" is defined by the Block model's first block at each depth. We have not swept the channel's length or
  tried two channels.
* The explanation for the late drop in output magnitude (R2 analogue) has not been tested by intervention.
* We did not re-run removal tests on V1/V2 checkpoints, so their embedding weight is assumed, by analogy with R5,
  to be non-functional.
* Promising next steps that follow directly: V3 (keys/values only, no readout) plus the AttnRes readout, as a
  near-free drop-in; V2 with per-head key/value routers; the 45-layer and 0.6B results with more seeds.

---

## Appendix A. First-round designs and why they failed

22 runs at 0.15b (20 layers, 1.6B tokens). Pre-set decision rule: a design beats Block if its paired difference
exceeds 2 x Block's seed sd (0.031) with the same sign in every seed. **No design passed.**

| design | idea at the time | what was wrong with the motivation | result |
|---|---|---|---|
| D1 hierarchical: individual outputs inside the current block | outputs grow inside a block, read as layers "out-shouting" the partial sum | paper Fig. 6 already shows block sizes 2-8 perform the same | -0.011 / +0.000 (2 seeds); sawtooth unchanged; within-block weights near uniform (re-learns the plain sum) |
| D2 separate Q and K/V routers on Block | a prior that keys want lexical features | none; it matched a real mechanism (B2) | -0.009 / -0.017: underpowered, kept, became V2 |
| D3a scale the embedding source (x32, learned) | embedding weight is non-functional, so "the model cannot retrieve token identity at depth" | a non sequitur: after the norm only weight ratios matter, and the identity-rich source the model re-reads is block 1, not the embedding | +0.002 / +0.005; readout weight on the embedding fell 0.17 -> 0.05 |
| D3b unit-norm values (weight = contribution) | make weights interpretable | no evidence that unequal magnitudes hurt | -0.004 (1 seed): null |
| D4 low-rank / full input-dependent query | paper's best ablation, made cheap | sound idea, buggy parameterisation (no 1/d scaling) | softmax saturated; invalid. Repaired in round 2 (R6) |
| D5 readout-only / body-only / one-block | decomposition | one-block predicted equal to baseline; paper Fig. 6 already said otherwise | each gains 0.015-0.017 over the baseline: led to B3 |
| D6 non-uniform blocks (fine at the bottom) | Full model's weights are sharp among early sources | cost function ignored source magnitudes; with them, the advantage shrank from 3.4x to 11% | dropped before training |
| fp32 residual stream, pure bf16 | numerics explain part of the gain | sound | fp32 stream: -0.002 / -0.0025 (null); without fp32 master weights both models lose ~0.08 |

Lessons that shaped round 2: derive designs from removal experiments, not from pictures; measure the noise floor
first and use 3 seeds per compared arm; make depth an axis of every experiment; read the paper's own ablation
figures before predicting.

## Appendix B. Zero-training diagnostics on the 0.6B checkpoints

| diagnostic | result | used for |
|---|---|---|
| embedding removal | beyond block 1: +0.0014 nats (49 consumers + readout); inside block 1: +7.7 | B1 |
| make routing static (token-mean weights) | all consumers +0.83; readout alone +0.11; pre-MLP +0.49 vs pre-attention +0.11; block-1 MLP inputs +0.014-0.051 each; mid-depth +0.0003-0.005 each; last layers + readout carry the rest | B3 |
| block removal | Block model loses 0.43-0.61 per middle block vs 0.34-0.46 for the baseline: blocks are *less* redundant, not more routable around | |
| readout statistics | per-token loss falls with readout entropy (2.07 -> 0.46 by decile): easy tokens are read from many depths, hard ones from the last block | |
| bf16 vs fp32 | AttnRes halves per-layer rounding of the stored state, but the loss effect is ~2e-4 for both models | numerics null |
| gradient routing | 30% of the gradient a source receives arrives through its key (being selected), not its value; for the embedding at the readout, more than half | sources are trained to be selectable |
| early-channel removal | see B2 | V1-V4 |

## Appendix C. Ideas killed before training (round 2)

| idea | pre-check on trained checkpoints | outcome |
|---|---|---|
| separate block sums for attention and MLP outputs | compression error of the Full model at equal source count | no better than more blocks (0.084 vs 0.083) |
| fine blocks at the bottom (old D6) | same proxy, weighted by source magnitude | 11% better than uniform, not 3.4x |
| "seeds differ because they find different routing solutions" | readout patterns of 9 runs vs loss | two routing families, uncorrelated with loss (r = 0.03) |

## Appendix D. Implementation

`modeling_qwen3_attnres.py` (`--test` runs 51 checks, including that each zero-initialised variant equals the
plain residual model).

| arm | flags |
|---|---|
| V1 | `--attn_res_body channel` |
| V2 | `--attn_res_body channel --attn_res_split_qkv` |
| V3 / V4 | `--attn_res_body channel --attn_res_readers kv` / `mlp`, `--no-attn_res_final` |
| V5 | `--attn_res_freeze_steps 200` / `500` |
| depth presets | `--preset 0.15b-L11` / default / `--preset 0.15b-L45` |

