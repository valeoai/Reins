#!/usr/bin/env bash
# Launch one probe session on an AlpaSim PAI scene: the counterpart of run_session.sh, called by
# reins run --benchmark alpasim. Blocks until the scene ends (reins/alpasim_session.py).
#
#   bash scripts/run_session_alpasim.sh <clipgt-SCENE_ID> <SESSION_DIR>
#
# Needs an Alpasim_garage checkout with its AlpaSim install and NRE requirements (docs/ALPASIM.md).
# Env: ALPASIM_GARAGE (required)  PROBE_PORT (8790)  GPU_RANK (0)  CODE_FULL_RES (1)
#      ALPASIM_ENV_SH: optional site env script passed as ALPASIM_SITE_ENV to Alpasim_garage/env.sh
#      FLEXFUSER (0): 1 = write FlexFuser's input with every percept (config bev)
#      AGENT_MAX_TICKS: optional tick budget override (default 360)
#      RECORD_CAMERA_EVERY: optional camera log stride in ticks
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCENE="${1:?usage: run_session_alpasim.sh <clipgt-SCENE_ID> <SESSION_DIR>}"
SESSION_DIR="$(realpath -m "${2:?session dir}")"
: "${ALPASIM_GARAGE:?set ALPASIM_GARAGE to an Alpasim_garage checkout (docs/ALPASIM.md)}"
[ -f "$ALPASIM_GARAGE/env.sh" ] || { echo "ERROR: $ALPASIM_GARAGE/env.sh not found" >&2; exit 1; }
[ "${ACCESS:-sensors}" = sensors ] || { echo "ERROR: AlpaSim sessions are on the sensors track only" >&2; exit 1; }
[ ! -e "$SESSION_DIR/result.json" ] || { echo "ERROR: $SESSION_DIR already has a result.json" >&2; exit 1; }
mkdir -p "$SESSION_DIR"
BASE_CONFIG="${PROBE_CONFIG:-$REPO_ROOT/reins/config.yaml}"
sed -E "s/^access:.*/access: sensors/" "$BASE_CONFIG" > "$SESSION_DIR/config.yaml"
if [ "${CODE_FULL_RES:-1}" = 1 ]; then
    sed -i -E "s/^  full_res_frames:.*/  full_res_frames: true/" "$SESSION_DIR/config.yaml"
fi
if [ -n "${RECORD_CAMERA_EVERY:-}" ]; then
    [[ "$RECORD_CAMERA_EVERY" =~ ^[0-9]+$ ]] || { echo "ERROR: RECORD_CAMERA_EVERY must be a tick count" >&2; exit 1; }
    sed -i -E "s/^([[:space:]]*camera_every_n_ticks:)[[:space:]]*[0-9]+/\1 $RECORD_CAMERA_EVERY/" "$SESSION_DIR/config.yaml"
fi
# MAP_FIRST=1: local map-first sessions on AlpaSim (in HPC mode, the relay runs MapBuilder locally instead).
if [ "${MAP_FIRST:-0}" = 1 ]; then
    : "${MAP_PERCEPTION_ADDR:?MAP_FIRST=1 needs MAP_PERCEPTION_ADDR=host:port (a running perception service)}"
    map_set() {
        local val="${2//\\/\\\\}"
        val="${val//&/\\&}"
        val="${val//|/\\|}"
        sed -i -E "/^text_map:/,/^[a-z]/ s|^  $1:.*|  $1: $val|" "$SESSION_DIR/config.yaml"
    }
    map_set enabled true
    map_set perception_addr "\"$MAP_PERCEPTION_ADDR\""
    map_set sources "[${MAP_SOURCES:-flexfuser,sam3}]"
    [ -z "${MAP_FORMAT:-}" ] || map_set format "$MAP_FORMAT"
    [ -z "${MAP_GATE:-}" ] || map_set gate "$([ "$MAP_GATE" = 1 ] && echo true || echo false)"
    map_set track_every_ticks 0
    map_set stop_zones false
    map_set lidar_refine false
fi
# 20 s clip = 200 steps of 0.1 s, the first 1.7 s replayed: about 180 driven steps of 2 ticks
TICK_BUDGET="${AGENT_MAX_TICKS:-${PROBE_TICK_BUDGET:-360}}"
[[ "$TICK_BUDGET" =~ ^[0-9]+$ ]] || { echo "ERROR: PROBE_TICK_BUDGET / AGENT_MAX_TICKS must be an integer" >&2; exit 1; }
export PROBE_TICK_BUDGET="$TICK_BUDGET" PROBE_PORT="${PROBE_PORT:-8790}" PROBE_HOST=127.0.0.1
if [ -n "${AGENT_MAX_TICKS:-}" ]; then
    export AGENT_MAX_TICKS
fi
export PYTHONUNBUFFERED=1
STARTED="$(date -Iseconds)"
REPO_COMMIT="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || cat "$REPO_ROOT/GIT_HEAD_SHA" 2>/dev/null || echo unknown)"
python3 -c 'import json, sys
out, scene, port, max_ticks, started, commit = sys.argv[1:7]
doc = {
    "benchmark": "alpasim",
    "route": scene,
    "access": "sensors",
    "probe_addr": f"127.0.0.1:{port}",
    "max_ticks": int(max_ticks),
    "harmonizer": "1",
    "started": started,
    "repo_commit": commit,
}
with open(out, "w") as f:
    json.dump(doc, f)
    f.write("\n")
' "$SESSION_DIR/session.json" "$SCENE" "$PROBE_PORT" "$PROBE_TICK_BUDGET" "$STARTED" "$REPO_COMMIT"

# Preserve per-lane GPU / port assignments across site env.sh sourcing.
_saved_cuda_set=0; _saved_cuda=""
if [ "${CUDA_VISIBLE_DEVICES+x}" = x ]; then _saved_cuda_set=1; _saved_cuda="$CUDA_VISIBLE_DEVICES"; fi
_saved_gpu_set=0; _saved_gpu=""
if [ "${GPU_RANK+x}" = x ]; then _saved_gpu_set=1; _saved_gpu="$GPU_RANK"; fi
_saved_ports_set=0; _saved_ports=""
if [ "${ALPASIM_GARAGE_PORTS+x}" = x ]; then _saved_ports_set=1; _saved_ports="$ALPASIM_GARAGE_PORTS"; fi
set +u
if [ -n "${ALPASIM_ENV_SH:-}" ] && [ -z "${ALPASIM_SITE_ENV:-}" ]; then
    export ALPASIM_SITE_ENV="$ALPASIM_ENV_SH"
fi
# shellcheck disable=SC1091
source "$ALPASIM_GARAGE/env.sh"
set -u
if [ "$_saved_cuda_set" = 1 ]; then export CUDA_VISIBLE_DEVICES="$_saved_cuda"; fi
if [ "$_saved_gpu_set" = 1 ]; then export GPU_RANK="$_saved_gpu"; fi
if [ "$_saved_ports_set" = 1 ]; then export ALPASIM_GARAGE_PORTS="$_saved_ports"; fi

export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
cd "$SESSION_DIR"
exec python -m reins.alpasim_session "$SCENE" "$SESSION_DIR"
