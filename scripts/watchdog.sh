#!/usr/bin/env bash
# Hard compute limit: at the deadline stop the queue, SIGINT all training runs (they register as
# "interrupted"), then SIGKILL whatever is left 120 s later.
#   nohup setsid bash scripts/watchdog.sh <hours> > logs/watchdog.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
mkdir -p logs
hours=${1:?hours}
deadline=$(( $(date +%s) + $(python3 -c "print(int(float('$hours')*3600))" 2>/dev/null || echo $((hours*3600))) ))
echo "$deadline $(date -d @$deadline '+%Y-%m-%d %H:%M:%S')" > logs/deadline.txt
echo "[watchdog] pid $$ deadline $(date -d @$deadline '+%F %T')"
while (( $(date +%s) < deadline )); do sleep 30; done
echo "[watchdog] $(date '+%F %T') deadline reached: stopping queue and training runs"
pkill -f "scripts/(run_queue|stage[0-9]+|pipeline).py" || true
pkill -INT -f "attnres(_vit)?\.train" || true
sleep 120
pkill -KILL -f "attnres(_vit)?\.train" || true
echo "[watchdog] $(date '+%F %T') done; remaining:"; pgrep -af "attnres(_vit)?\.train" || echo none
