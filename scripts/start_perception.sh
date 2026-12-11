#!/usr/bin/env bash
# Start the perception tools in the background and wait until they answer (configs depseg and bev).
#
#   bash scripts/start_perception.sh          # Depth Pro 2 + SAM 3, and the BEV segmentation service if installed
#
# Log: sessions/perception.log. Stop: kill the PID it prints. Needs ~20 GB of GPU memory next to
# CARLA's ~8 GB; on smaller cards set PERCEPTION_SEGMENT_DEVICE=cuda:1 (see run_perception_server.sh).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${PERCEPTION_PORT:-8795}"
if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then echo "perception already running on :$PORT"; exit 0; fi
[ -x "$REPO_ROOT/.venv-bev/bin/python" ] && export BEV="${BEV:-1}"
mkdir -p "$REPO_ROOT/sessions"
nohup bash "$REPO_ROOT/scripts/run_perception_server.sh" > "$REPO_ROOT/sessions/perception.log" 2>&1 &
PID=$!
echo "perception service starting (pid $PID, bev=${BEV:-0}); loading models can take a few minutes"
for _ in $(seq 1 120); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then echo "perception service up on :$PORT (pid $PID)"; exit 0; fi
    kill -0 "$PID" 2>/dev/null || { echo "ERROR: it exited; see sessions/perception.log" >&2; tail -20 "$REPO_ROOT/sessions/perception.log" >&2; exit 1; }
    sleep 5
done
echo "ERROR: not up after 10 minutes; see sessions/perception.log" >&2; exit 1
