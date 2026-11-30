# Week-12 freeze checklist (spec §10)

Status as of 2026-11-30.

| # | item | status | evidence |
|---|---|---|---|
| 1 | Paper, claim, tier and deviations explicit | done | `docs/SCOPE.md`, `PROTOCOL.md` §1, §7; report §1, §3 |
| 2 | Data, split, metrics, baselines, compute contract frozen | done; Track Q: source, held-out split and tokenizer documented, checksums not recorded | `PROTOCOL.md` §4, `data/README.md` |
| 3 | Installs in a clean environment; smoke test runs | done: clean venv (`environment/requirements.lock.txt`): Track S smoke passes (re-run 2026-11-30); Track Q self-test passes except one CPU-fp32 absolute tolerance | `logs/qwen3_selftest.txt` |
| 4 | Every reported result links to commit, config, registered run, artefact | done; Track Q results linked to document section, figure and command flags (raw training logs are not part of the repository) | `results/CLAIMS_TO_ARTIFACTS.md`, `experiments/registry_full.csv` |
| 5 | Repeated runs and uncertainty | done: ≥3 seeds (S), 1–3 seeds with stated noise floor (Q) | report §4 |
| 6 | Claim status separate from tier/fidelity | done: H2 supported; H1 reproduced (pattern), pre-registered scalar not met; overall partially supported under rule §6.2 | `docs/SCOPE.md` §4 |
| 7 | 3 hypotheses, 2 pilots, 1 full evaluation | done: S A–D (full: A, D), Q V1–V5 (full: V2) | report §6–7 |
| 8 | Controls, ablations, negative results, limitations preserved | done | `experiments/negative_results.md`, `logs/incidents.jsonl`, report §8 |
| 9 | AI_USAGE.md, agent evidence, critical-review episode | done (Track S ledger A, Track Q prompts B) | `AI_USAGE.md`, `logs/agents/` |
| 10 | Licences, citations, provenance, data egress, secret scan | done; reference list checked (authors, venues, arXiv IDs) | `LICENSES.md`, `logs/agents/DATA_EGRESS.md`, `logs/secret_scan.txt` |
| 11 | CONTRIBUTIONS.md accurate | done (three members) | `CONTRIBUTIONS.md` |
| 12 | Report, deck, demo instructions match the tag | done: `report/report.pdf`, `presentation/attnres_deck.pptx`, `docs/DEMO.md` | create the tag after items above: `git tag -a week12-freeze -m "Week 12 freeze"` |

**Deterministic artefact hash (for the peer audit, `docs/PEER_AUDIT.md` step 4):**
`sha256(results/TABLES.md) = f2b7b96523c2b50e47fca9a563d8c13c1adb111d96e46f161dc599abfe5adeba`

Sign-off (each member, date): Member A (Weibin Li) ________  Member B (Junchang Wang) ________  Member C (Qiao Zhao) ________
