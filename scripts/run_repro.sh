#!/usr/bin/env bash
# Launch the registered runs of PROTOCOL.md §9. Run on the GPU host:
#   GPUS="4 5 6" bash scripts/run_repro.sh bench
#   GPUS="4 5 6" bash scripts/run_repro.sh lrsweep
#   GPUS="4 5 6" LR=2e-3 bash scripts/run_repro.sh repro
# One job per GPU in parallel; jobs on the same GPU run sequentially. Logs -> logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
export PYTHONPATH=src
: "${ATTNRES_DATA:?set ATTNRES_DATA to the folder containing wikitext103/}"
read -ra G <<< "${GPUS:-0}"
mkdir -p logs
stage=${1:?usage: run_repro.sh bench|lrsweep|repro}

jobs=()
case $stage in
  bench)
    for m in baseline full block; do
      jobs+=("--set group=bench model.residual=$m train.max_steps=30 train.eval_interval=1000 train.eval_max_windows=8 train.registry=logs/bench_registry.csv train.out_dir=logs/bench_runs --note throughput-benchmark")
    done ;;
  lrsweep)
    for lr in 1e-3 2e-3 4e-3; do
      jobs+=("--set group=lrsweep-v1 model.residual=baseline train.seed=100 train.lr=$lr --note lr-sweep")
    done ;;
  repro)
    : "${LR:?set LR to the value chosen by the sweep}"
    for m in baseline full block; do
      jobs+=("--set group=repro-v1 model.residual=$m train.lr=$LR train.seed=0 --note repro"
             "--set group=repro-v1 model.residual=$m train.lr=$LR train.seed=1 --note repro"
             "--set group=repro-v1 model.residual=$m train.lr=$LR train.seed=2 --note repro")
    done ;;
  *) echo "unknown stage $stage"; exit 1 ;;
esac

# round-robin jobs over GPUs; each GPU runs its queue sequentially
for gi in "${!G[@]}"; do
  (
    for ji in "${!jobs[@]}"; do
      (( ji % ${#G[@]} == gi )) || continue
      tag="${stage}_${ji}"
      echo "[gpu ${G[$gi]}] $tag: ${jobs[$ji]}"
      # shellcheck disable=SC2086
      CUDA_VISIBLE_DEVICES=${G[$gi]} $PY -m attnres.train --config configs/base.yaml ${jobs[$ji]} \
        > "logs/${tag}.log" 2>&1 || echo "[gpu ${G[$gi]}] $tag FAILED (see logs/${tag}.log; registered as failed)"
    done
  ) &
done
wait
echo "stage $stage finished"
