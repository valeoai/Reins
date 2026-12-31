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

PY="python3"
command -v "$PY" >/dev/null 2>&1 || PY="${PERCEPTION_PY:-$REPO_ROOT/.venv-perception/bin/python}"

is_ready() {
    "$PY" -c '
import json, sys, urllib.error, urllib.request

port = sys.argv[1]
need_scene = sys.argv[2] == "1" or bool(sys.argv[3])
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
try:
    with opener.open(f"http://127.0.0.1:{port}/health", timeout=5) as r:
        if r.status != 200:
            sys.exit(1)
        raw = r.read()
except Exception:
    sys.exit(1)
if not need_scene:
    sys.exit(0)
try:
    h = json.loads(raw)
except ValueError:
    h = None
if isinstance(h, dict):
    if h.get("scene_configured") is False:
        sys.exit(1)
    if "scene_ok" in h:
        sys.exit(0 if h["scene_ok"] else 1)
req = urllib.request.Request(f"http://127.0.0.1:{port}/scene", data=b"{}", method="POST")
try:
    with opener.open(req, timeout=10) as r:
        sys.exit(0 if r.status == 200 else 1)
except urllib.error.HTTPError as e:
    body = e.read()
    ok = (400 <= e.code < 500 and e.code != 404) or (
        e.code == 500 and b"KeyError" in body and (b"image_b64" in body or b"rig_to_centre_m" in body)
    )
    sys.exit(0 if ok else 1)
except Exception:
    sys.exit(1)
' "$PORT" "${BEV:-0}" "${SCENE_ADDR:-}"
}

if is_ready; then
    if [ -n "${BEV_CHECKPOINT:-}" ]; then
        PROBE="$(curl -sf --noproxy '*' -X POST -H 'Content-Type: application/json' -d '{"lidar_probe":true}' "http://127.0.0.1:$PORT/scene" 2>/dev/null || true)"
        WANT_LIDAR=$([[ "$BEV_CHECKPOINT" == *noradar* ]] && echo true || echo false)
        if [ -n "$PROBE" ] && ! echo "$PROBE" | grep -q "\"lidar_used\"[[:space:]]*:[[:space:]]*$WANT_LIDAR"; then
            echo "ERROR: perception already running on :$PORT with a different BEV checkpoint (lidar_used != $WANT_LIDAR); stop it first to switch BEV_CHECKPOINT" >&2
            exit 1
        fi
    fi
    echo "perception already running on :$PORT"
    exit 0
fi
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
