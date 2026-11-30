# Attention Residuals at small scale: reproduction and an early-channel variant

This project studies *Attention Residuals* (AttnRes; Kimi Team, arXiv 2603.15031). AttnRes replaces the fixed unit-weight sum of a residual stream with a learned softmax over
earlier layer outputs (Full AttnRes) or over block sums (Block AttnRes). The paper argues that this flexible
depth-wise aggregation improves capability and changes the numerical behaviour of intermediates and gradients:
bounded magnitudes and more uniform gradients. Deployment and systems aspects are out of scope.

We use dense Qwen3-shaped models (77M-441M non-embedding parameters, 0.5-6.2B cosmopedia tokens, AdamW). The study
has two parts:

| part | document | question |
|---|---|---|
| reproduction | [`TRACK_Q_REPRODUCTION.md`](TRACK_Q_REPRODUCTION.md) | Do the paper's claims hold at small scale, and does its explanation hold? |
| own variants | [`TRACK_Q_VARIANTS.md`](TRACK_Q_VARIANTS.md) | What does AttnRes actually use, and can a simpler mechanism do the same or better? |

## Main results

**1. The paper's empirical claims reproduce.**

| claim | paper | ours |
|---|---|---|
| lower loss than PreNorm baseline | 0.020-0.026 (Table 2), 0.019-0.063 (Fig. 7) | 0.042 (0.6B), 0.049 ± 0.009 (0.15b, 3 seeds); lower at every evaluation |
| gain grows with depth | Fig. 7 | 0.054 / 0.067 / 0.097 at 11 / 20 / 45 layers (equal params) |
| Block recovers most of Full | 69-96% | 94% (0.6B); one block alone 31% (paper: 31%) |
| content-dependent weights matter | static mixing keeps 59% | static mixing keeps 48% |

**2. The paper's explanation holds less well.**
* Bounded magnitudes (R2): Block shows them, as a sawtooth. But a one-block AttnRes model with baseline-like
  growth still gains, and our best variant has no magnitude control at all.
* Uniform gradients (R3): only the gradient w.r.t. the hidden state becomes more uniform (7x → 3.8x across
  layers). Weight gradients do not, and AdamW update sizes are flat for every model.
* Learned patterns (R5): the embedding's large softmax weight is non-functional (removing it costs 0.0014 nats).
  Weight maps overstate use.
* Not reproduced: the sliding-window ablation (ours is 0.42 nats *worse* than the baseline, 1 seed), and the gap
  widening late in training (ours is set early and then stays flat).

**3. What AttnRes actually uses at this scale.** Removal experiments on trained checkpoints show that long-range
depth reading is essentially **one early channel**: the output of the first few layers. Removing it costs
1.0-1.7 nats; removing any other block costs 0.04-0.16. It is read by typed readers, chiefly late attention
through its **keys and values** (deep queries, shallow keys/values). In a plain residual stream this channel is
diluted as the stream grows with depth.

**4. Our variant: early channel + separate Q / K/V routers (3 sources per sublayer at any depth).**

| | Block AttnRes | ours (V2) |
|---|---|---|
| gain over baseline, 11 / 20 / 45 layers | 0.054 / 0.067 / 0.097 | **0.059 / 0.073 / 0.106** (109% of Block at each depth) |
| paired vs Block | | 0.0063 lower, 6 of 7 seed pairs, p = 0.025 |
| 0.6B, 6.2B tokens (1 seed) | 1.3851 | **1.3822** (Full: 1.3824) |
| sources per sublayer | grows with depth (7-9; Full up to 57) | 3, constant |
| bounded magnitudes / uniform gradients | yes / partly | no / no |

* The depth-dependent part of AttnRes's gain is the early channel: it adds 0.017 → 0.043 nats from 11 to 45
  layers, while attention over the remaining blocks adds 0.008 → 0.000.
* Keys/values alone, given the channel on a plain baseline, recover 39% of Block's gain. MLPs alone recover 10%.
* The gain is acquired early in training. Freezing routing for the first 24% of training loses half of it for good.
* Caveats: the 0.6B comparisons have one seed per model, and the 0.003 margin over Block there is below seed noise.

## Figures

| figure | content |
|---|---|
| `results/figures/qwen3/repro/repro_1_loss.png` | R1: loss curves, gap over training, gain vs model shape |
| `results/figures/qwen3/repro/repro_2_magnitude.png`, `repro_3_gradients.png` | R2 / R3: magnitudes and gradients across depth |
| `results/figures/qwen3/repro/repro_4_granularity.png`, `repro_5_full_0.6b.png` | R4: block granularity; Full vs Block at 0.6B |
| `results/figures/qwen3/0.6b/alpha_maps_block.png`, `results/figures/qwen3/insight/early_channel.png` | R5: weight vs contribution; removal experiments |
| `results/figures/qwen3/story/r6_ablations.png`, `r7_depth.png` | R6: Table-4 arms; R7: depth |
| `results/figures/qwen3/r2/gain_by_depth.png`, `confirm_0.6b.png` | variants: gains by depth and arm; 0.6B confirmation |
| `results/figures/qwen3/story/var_profiles.png`, `var_routing.png`, `var_warmup.png` | variants: magnitudes/gradients, learned routing, warm-up |


## Where the Track Q files are

| what | path |
|---|---|
| model (Qwen3-shaped AttnRes, 51 correctness checks) | `src/attnres_qwen3/modeling_qwen3_attnres.py` (`python src/attnres_qwen3/modeling_qwen3_attnres.py --test`; output in `logs/qwen3_selftest.txt`) |
| packed variable-length attention, data loader | `src/attnres_qwen3/varlen_attention.py`, `src/attnres_qwen3/multipack_loader.py` |
| training (DDP), study hooks for magnitudes/gradients | `src/attnres_qwen3/train.py`, `src/attnres_qwen3/study_hooks.py` (`torchrun --nproc_per_node N src/attnres_qwen3/train.py --preset 0.15b --mode block ...`; flags in `TRACK_Q_VARIANTS.md` App. D) |
| corpus token statistics | `scripts/qwen3_data_stats.py` |
| write-ups | `docs/TRACK_Q_REPRODUCTION.md`, `docs/TRACK_Q_VARIANTS.md` |
| figures | `results/figures/qwen3/` |
| coding-agent prompts | `logs/agents/track_Q_prompts.md` (ledger: `AI_USAGE.md` section B) |
