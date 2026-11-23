# Track Q — traceability status and open items (for the track owner, Member B)

The spec's evidence gate (§8) requires that every reported result link to the code, configuration, registered run and saved output that produced it.

**Present in this repository**
- the code that defines every arm (`modeling_qwen3_attnres.py`, `train.py`, flags in `variants.md` App. D);
- the 51-check correctness suite (`python modeling_qwen3_attnres.py --test`; result in `logs/qwen3_selftest.txt`);
- the analysis write-ups (`reproduction.md`, `variants.md`) and their figures (`figs/`).

**Open items.** Only the owner can supply these; nothing below may be reconstructed or estimated by others.

| item | why it is needed | suggested form |
|---|---|---|
| `results.md` (the full log cited by `reproduction.md` line 9) | source of every Track Q number | commit as `qwen3_track/results.md` |
| run registry | spec §5.3 | `qwen3_track/registry.csv` with run_id, timestamp, git commit, config, data version, seed, hardware, runtime, cost, status, final val loss, artifact path, notes, one row per run (incl. failed and first-round runs, ~60 runs) |
| resolved configs | exact configuration per run | each run's `<out_dir>/config.yaml` (written by `train.py`) under `qwen3_track/configs/` |
| metric logs | curves behind every figure | TensorBoard event files or exported CSV of `val/loss` and `study/*` scalars (small); large `study/*.pt` may stay outside git with a path |
| commands | spec §5.2 "exact configuration and command for every table/figure" | one line per figure in `qwen3_track/COMMANDS.md` |
| data provenance | spec §5.1 | cosmopedia-v2 revision / shard list, tokenizer revision, token counts, SHA-256 of the tokenised cache or shard list |
| environment | locked environment | `pip freeze` of the training environment (torch, flash-attn-4, transformers versions, GPU type) |
| compute | spec §2.3 and §5.3 | GPU type and count, GPU-hours per run or per experiment family |
| checkpoints used for removal experiments | Q5 / App. B diagnostics | path and SHA-256 of the 0.6B baseline/Block/Full/V2 checkpoints, plus the script used for the removal tests |
| agent use | spec §4 | the track's own consequential agent interactions in `AI_USAGE.md` (table B) |
