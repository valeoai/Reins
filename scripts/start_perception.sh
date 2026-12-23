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
[ -x "$REPO_ROOT/.venv-bev/bin/python" ] && export BEV="${BEV:-1}"

is_ready() {
    local body rc code
    body="$(curl -sf --noproxy '*' "http://127.0.0.1:$PORT/health" 2>/dev/null)" || return 1
    if [ "${BEV:-0}" = "1" ]; then
        rc=0
        python3 -c '
import json, sys
d = json.loads(sys.argv[1])
if "scene_ok" in d:
    sys.exit(0 if d["scene_ok"] else 1)
sys.exit(2)
' "$body" 2>/dev/null || rc=$?
        if [ "$rc" -eq 0 ]; then
            return 0
        elif [ "$rc" -eq 1 ]; then
            return 1
        fi
        code="$(curl -s --noproxy '*' -o /dev/null -w '%{http_code}' -X POST -d '{}' "http://127.0.0.1:$PORT/scene" 2>/dev/null || echo 000)"
        [ "$code" -eq 200 ] || { [ "$code" -ge 400 ] && [ "$code" -lt 500 ] && [ "$code" -ne 404 ]; }
        return $?
    fi
    return 0
}

if is_ready; then echo "perception already running on :$PORT"; exit 0; fi
mkdir -p "$REPO_ROOT/sessions"
nohup bash "$REPO_ROOT/scripts/run_perception_server.sh" > "$REPO_ROOT/sessions/perception.log" 2>&1 &
PID=$!
echo "perception service starting (pid $PID, bev=${BEV:-0}); loading models can take a few minutes"
for _ in $(seq 1 120); do
    if is_ready; then echo "perception service up on :$PORT (pid $PID)"; exit 0; fi
    kill -0 "$PID" 2>/dev/null || { echo "ERROR: it exited; see sessions/perception.log" >&2; tail -20 "$REPO_ROOT/sessions/perception.log" >&2; exit 1; }
    sleep 5
done
echo "ERROR: not up after 10 minutes; see sessions/perception.log" >&2; exit 1
