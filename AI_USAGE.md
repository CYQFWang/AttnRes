# AI usage record

Every important coding-agent interaction is listed here: task, tool, decision, human checks and evidence.
Phases: **P1** paper understanding / code review / reproduction planning, **P2** implementation /
testing / debugging / runs, **P3** improvement design / result analysis / critical review.
No credentials, personal data or restricted data were shared with agents.

| # | Date | Phase | Tool | Task | Agent output / suggestion | Team decision (accept / change / reject) and reason | Human checks done | Evidence |
|---|---|---|---|---|---|---|---|---|
| 1 | 2026-11-18 | P1 | Claude Code (Claude Opus 5.5) | Summarise the course requirements and the group discussion; propose a feasible low-compute plan | Scaled-faithful plan: 16-layer ~28M dense model on WikiText-103; baseline / Full / Block (S=4); 3 seeds; H1 (magnitude) primary, H2 (loss) secondary; 3 improvement ideas | _TODO (team)_ | _TODO: check the paper numbers it quoted (Table 1, ablation table) against the PDF_ | session transcript (export) |
| 2 | 2026-11-18 | P1 | Claude Code | Critical review of the claimed metric | Pointed out that for AttnRes the layer input is a softmax-weighted (convex) combination, so "smaller hidden-state magnitude" is partly true by construction; suggested also logging sublayer-output RMS (M2) and the accumulated state (M3) | _TODO (team): accept / change / reject, with reason_ | _TODO_ | PROTOCOL.md §6.1 |
| 3 | 2026-11-19 | P2 | Claude Code | Write the protocol draft and the code skeleton (model, data, training, metrics, tests, smoke check, aggregation) | Initial commit of `src/`, `tests/`, `scripts/`, `PROTOCOL.md` | _TODO (team)_ | _TODO: each member reviews one module; rerun `bash scripts/smoke.sh`_ | commit `<hash>` |
| 4 | 2026-11-19 | P2 | Claude Code | Self-found bug during the smoke check | `aggregate.py` read a growth-ratio scalar stored by runs made *before* a fix to `growth_ratio` (shallow models), mixing two definitions. Changed it to recompute G from the raw per-layer stats | _TODO (team)_ | _TODO: confirm with `runs_smoke/agg/summary.md`_ | `scripts/aggregate.py::gr` |
| 5 | 2026-11-19 | P2 | Claude Code | Throughput benchmark and optimisation | Full AttnRes ran at 15k tok/s (≈2 h/run). Agent rewrote depth attention to cache parameter-free normalised keys and fold the RMSNorm weight into the query (mathematically identical), raising throughput to 48k (Full) and 88k (Block) tok/s | _TODO (team)_ | Agent added a test comparing logits **and gradients** with the literal formula; _team: re-derive the identity w·(g⊙n) = (w⊙g)·n_ | `tests/test_model.py::test_cached_key_path_equals_reference`, `logs/bench_runs/` |
| 6 | 2026-11-19 | P2 | Claude Code | Bugs found while launching | (a) run_id collision for identical configs started in the same second, fixed with a PID suffix; (b) `--set train.lr=1e-3` parsed as a string by YAML 1.1, so the first LR sweep failed before creating runs, fixed in `load_config` | _TODO (team)_ | _TODO_ | `logs/queue.jsonl`, `logs/incidents.jsonl`, `logs/failed_attempt1/` |
| 7 | 2026-11-19 | P2/P3 | Claude Code | Session plan with 8×A100 for 7 h | Protocol amendment v0.2 (§13): wider LR sweep, Block LR sensitivity, block-size ablation, pilots A/B, and a pre-registered pilot→full-test rule with disjoint seeds; automated by `scripts/pipeline.py` | _TODO (team)_ | _TODO: check that §13 was written before the runs (file timestamps / registry start times)_ | `PROTOCOL.md` §13, `logs/pipeline.log` |

## Agent-suggestion check (required case)
_Document at least one suggestion the team checked and then accepted, changed or rejected, with the reason. Candidates: #2 (metric definition) or the LR-sweep / seed design in PROTOCOL.md §4.4–4.5._
