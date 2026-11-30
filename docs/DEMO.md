# Demonstration script (≈10 minutes, works on CPU; a GPU makes step 3 faster)

```bash
cd attnres_repro && source .venv/bin/activate       # or any env with requirements.txt
export ATTNRES_DATA=/data/extra/datasets             # prepared data (see README §2)
```

1. **System check (1 min)**: unit tests + 60-step synthetic runs of baseline / Full / Block.
   ```bash
   bash scripts/smoke.sh                             # ends with "SMOKE CHECK PASSED"
   ```
   Point out these tests:
   - `test_block_size_one_equals_full`: Block with S=1 is exactly Full AttnRes.
   - `test_block_matches_paper_equations`: an independent implementation of the paper's Eq. 5–6.
   - `test_cached_key_path_equals_reference`: the fast implementation equals the literal formula, including gradients.
   - `test_uniform_model_perplexity_equals_vocab`: a known-answer check of the evaluation code.

2. **Reproduce every table and figure from the saved outputs (30 s)**.
   ```bash
   python scripts/report_tables.py | head -40        # results/TABLES.md
   python scripts/make_figures.py > /dev/null        # results/figures/
   ```
   Show `fig1_training_dynamics_repro-v1.png`. Panel (b) is the paper's Fig. (b): the baseline residual stream grows, while Block AttnRes resets every block.

3. **Load a trained checkpoint and evaluate it on the test split (1–2 min)**.
   ```bash
   ls /data/extra/weights/cisc8006/ | head
   python scripts/demo_eval.py --ckpt /data/extra/weights/cisc8006/repro-v1-rerun-block-S4-lr0.002-s0-*.pt --split test --max-windows 16
   python scripts/demo_eval.py --ckpt /data/extra/weights/cisc8006/repro-v1-rerun-baseline-lr0.002-s0-*.pt --split test --max-windows 16
   ```
   This prints the loss and perplexity and, for AttnRes, where each sublayer reads from. The early layers read almost only the embedding; later layers mix several blocks.

4. **Trace any number to its run**. Pick a row of `results/TABLES.md`, find its `run_id` in `experiments/registry.csv`, and open its run folder:
   - `runs/<run_id>/config.yaml`, `meta.json` (code hash, commit), `metrics.jsonl`, `final.json`;
   - the code snapshot `experiments/code_snapshots/code-<code_sha>.tar.gz`.

5. **Improvement D in one picture**. Open `results/figures/fig10_entropy_trajectories.png`:
   - MLM Block AttnRes collapses within 200 steps;
   - with the depth-query LR ×0.1 it does not;
   - the right panel shows the loss consequence.

Optional, with a GPU: a short real run (about 2 minutes):
`PYTHONPATH=src python -m attnres.train --config configs/base.yaml --set group=demo model.residual=block train.max_steps=200 train.eval_interval=100 train.out_dir=runs_demo train.registry=runs_demo/registry.csv`
