# Peer-audit packet (sanitised; spec §6, Week 11)

No credentials, private annexes or restricted data are needed. The audit runs only the published smoke tests and checks fixed outputs; no training.

1. Environment (CPU is enough):
   ```bash
   uv venv .venv --python 3.12 && source .venv/bin/activate
   uv pip install -r environment/requirements.lock.txt
   ```
2. Track S smoke test: `bash scripts/smoke.sh` → expected last line `SMOKE CHECK PASSED` (pytest: all tests pass).
3. Track Q self-test: `python src/attnres_qwen3/modeling_qwen3_attnres.py --test` → expected: all checks pass (see `logs/qwen3_selftest.txt`).
4. Deterministic artefact check (no data needed; uses committed run outputs):
   ```bash
   python scripts/report_tables.py > /dev/null && sha256sum results/TABLES.md
   ```
   The expected SHA-256 at the freeze tag is recorded in `docs/FREEZE_CHECKLIST.md`.
5. Claim-to-artifact spot check: pick one row of `results/CLAIMS_TO_ARTIFACTS.md`, open the run folders of its group, and confirm that `final.json` matches the table.

Record the audit result (pass/fail per step, environment, date) in `docs/AMENDMENTS.md` → "Peer audit". Repairs are recorded there too, and the original result is kept.
