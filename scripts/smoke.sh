#!/usr/bin/env bash
# One-command system check (CPU, ~1 min): unit tests + a 60-step run of every residual variant
# on a synthetic stream; fails if any variant does not reduce validation loss.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
export PYTHONPATH=src OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
$PY -m pytest -q
rm -rf runs_smoke
for mode in baseline full block; do
  $PY -m attnres.train --config configs/smoke.yaml --set model.residual=$mode --note smoke > /dev/null
done
$PY - <<'PY'
import json, pathlib, sys
ok = True
for d in sorted(pathlib.Path("runs_smoke").glob("smoke-*")):
    f = json.loads((d / "final.json").read_text())
    good = f["val_loss"] < f["initial_val_loss"] - 0.5
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} {d.name}: val_loss {f['initial_val_loss']:.3f} -> {f['val_loss']:.3f}")
sys.exit(0 if ok else 1)
PY
echo "SMOKE CHECK PASSED"
