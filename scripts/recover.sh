#!/usr/bin/env bash
# After a container disconnect: restart the watchdog (same deadline) and both session-3 queues.
# Finished LM jobs are skipped (config hash already ok in the registry); FineWeb jobs resume from their
# last 1000-step state. Killed runs must first be marked (see experiments/README.md).
set -eu
cd "$(dirname "$0")/.."
export ATTNRES_DATA=${ATTNRES_DATA:-/data/extra/datasets}
dl=$(cut -d' ' -f1 logs/deadline.txt); hrs=$(python3 -c "import time;print(($dl-time.time())/3600)")
pgrep -f scripts/watchdog.sh >/dev/null || nohup setsid bash scripts/watchdog.sh "$hrs" >> logs/watchdog.log 2>&1 < /dev/null &
PY=.venv/bin/python
nohup setsid $PY scripts/run_free.py --jobs experiments/jobs/stage10_fineweb.txt --gpus 0,1,2,3 --est-min 20 --skip-done >> logs/stage10_fineweb.log 2>&1 < /dev/null &
nohup setsid $PY scripts/run_free.py --jobs experiments/jobs/stage10_short.txt --gpus 4,5,6,7 --est-min 25 --skip-done >> logs/stage10_short.log 2>&1 < /dev/null &
echo "recovery launched"
