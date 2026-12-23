#!/usr/bin/env bash
# Launch one Reins probe session on a Tail2Drive route (CARLA 1.0 + Tail2Drive runtime).
# Counterpart of scripts/run_session.sh and scripts/run_session_alpasim.sh; called by
# `reins run --benchmark tail2drive`.
#
#   bash scripts/run_session_tail2drive.sh <SCENARIO_ID | ROUTE_XML> [SESSION_DIR]
#   bash scripts/run_session_tail2drive.sh busstop-0006
#
# Env: TAIL2DRIVE_ROOT ($REPO_ROOT/third_party/tail2drive)
#      T2D_CARLA_ROOT ($HOME/carla-1.0; must contain CarlaUnreal.sh — CARLA 0.9.15 is NOT supported)
#      T2D_CARLA_BIN  optional direct Shipping binary (CarlaUnreal-Linux-Shipping), e.g. on shared HPC
#                     installs where CarlaUnreal.sh fails trying to chmod the binary
#      CARLA_RUN_DIR  optional writable dir for UE's HOME/.config/Epic (default $SESSION_DIR/carla_home)
#      T2D_CARLA_QUALITY (Epic)
#      CORNER_RUNTIME ($TAIL2DRIVE_ROOT/.runtime/carla-garage/Bench2Drive)
#      CORNER_PACKS ($TAIL2DRIVE_ROOT/content-packs)
#      T2D_PYTHON ($REPO_ROOT/.venv-tail2drive/bin/python, or python3 if unset/missing)
#      ACCESS (privileged | sensors | dense; default = config's `access`)
#      GPU_RANK (0)  CARLA_PORT (20000)  TM_PORT (CARLA_PORT+20000)  TM_SEED (1 = Tail2Drive release seed)
#      CORNER_BLOCKED_S (60 = Tail2Drive release blocked timeout)
#      PROBE_CONFIG (reins/config.yaml)  PROBE_PORT / PROBE_HOST (from config)
#      CARLA_EXTERNAL=1 to reuse an already-running CARLA 1.0 server on CARLA_PORT
#      SIM_RECORD (1): CARLA recorder log into SESSION_DIR; 0 turns it off
#      RECORD_CAMERA_EVERY, GT_DENSE, PRIV_EXTRAS, INFO_EXTRAS, CODE_FULL_RES, PID_*, MAP_*: same as run_session.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROUTE_ARG="${1:?usage: run_session_tail2drive.sh <SCENARIO_ID | ROUTE_XML> [SESSION_DIR]}"

TAIL2DRIVE_ROOT="${TAIL2DRIVE_ROOT:-$REPO_ROOT/third_party/tail2drive}"
CORNER_RUNTIME="${CORNER_RUNTIME:-$TAIL2DRIVE_ROOT/.runtime/carla-garage/Bench2Drive}"
CORNER_PACKS="${CORNER_PACKS:-$TAIL2DRIVE_ROOT/content-packs}"
T2D_BUNDLE="$TAIL2DRIVE_ROOT/release/tail2drive-75"
T2D_MANIFEST="$T2D_BUNDLE/manifest.json"

if [ ! -f "$T2D_MANIFEST" ]; then
    echo "ERROR: Tail2Drive checkout not found at $TAIL2DRIVE_ROOT (run: bash scripts/setup_tail2drive.sh)" >&2
    exit 1
fi
if [ ! -f "$CORNER_RUNTIME/leaderboard/leaderboard/leaderboard_evaluator.py" ]; then
    echo "ERROR: Tail2Drive runtime not found at $CORNER_RUNTIME (run: bash scripts/setup_tail2drive.sh)" >&2
    exit 1
fi

# Never fall back to CARLA 0.9.15: accept CARLA_ROOT only if it is a CARLA 1.0 build.
if [ -z "${T2D_CARLA_ROOT:-}" ]; then
    if [ -n "${CARLA_ROOT:-}" ] && { [ -x "$CARLA_ROOT/CarlaUnreal.sh" ] || [ -x "$CARLA_ROOT/CarlaUnreal/Binaries/Linux/CarlaUnreal-Linux-Shipping" ]; }; then
        T2D_CARLA_ROOT="$CARLA_ROOT"
    else
        T2D_CARLA_ROOT="$HOME/carla-1.0"
    fi
fi
if [ -z "${CARLA_EXTERNAL:-}" ]; then
    if [ -n "${T2D_CARLA_BIN:-}" ]; then
        if [ ! -x "$T2D_CARLA_BIN" ]; then
            echo "ERROR: T2D_CARLA_BIN is not executable: $T2D_CARLA_BIN" >&2
            exit 1
        fi
    elif [ ! -x "$T2D_CARLA_ROOT/CarlaUnreal.sh" ]; then
        echo "ERROR: no CARLA 1.0 server (CarlaUnreal.sh) at T2D_CARLA_ROOT=$T2D_CARLA_ROOT" >&2
        echo "       Tail2Drive requires CARLA 1.0 with AdditionalMaps 1.0 (NOT CARLA 0.9.15)." >&2
        echo "       (Or set T2D_CARLA_BIN to CarlaUnreal-Linux-Shipping on shared HPC installs.)" >&2
        exit 1
    fi
fi

if [ ! -d "$CORNER_PACKS" ] || [ -z "$(find "$CORNER_PACKS" -maxdepth 2 -name carla-pack.json -print -quit 2>/dev/null)" ]; then
    echo "ERROR: no Tail2Drive content packs found in CORNER_PACKS=$CORNER_PACKS" >&2
    echo "       Run: bash scripts/setup_tail2drive.sh" >&2
    exit 1
fi

if [ -n "${T2D_PYTHON:-}" ]; then
    PY="$T2D_PYTHON"
elif [ -x "$REPO_ROOT/.venv-tail2drive/bin/python" ]; then
    PY="$REPO_ROOT/.venv-tail2drive/bin/python"
else
    PY="$(command -v python3)"
fi

# Resolve route XML and verify SHA-256 against the pinned manifest when present.
if [ -f "$ROUTE_ARG" ]; then
    ROUTES="$(realpath "$ROUTE_ARG")"
elif [ -f "$T2D_BUNDLE/routes/${ROUTE_ARG}.xml" ]; then
    ROUTES="$T2D_BUNDLE/routes/${ROUTE_ARG}.xml"
else
    echo "ERROR: no Tail2Drive route '$ROUTE_ARG' (expected a scenario id like busstop-0006 or an XML path)" >&2
    exit 1
fi
ROUTE_STEM="$(basename "$ROUTES" .xml)"

SHA_OUT="$("$PY" - "$T2D_MANIFEST" "$TAIL2DRIVE_ROOT" "$ROUTE_STEM" "$ROUTES" <<'PY'
import hashlib, json, sys
from pathlib import Path
manifest = json.loads(Path(sys.argv[1]).read_text())
t2d_root, stem, route_path = Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
r_sha = hashlib.sha256(route_path.read_bytes()).hexdigest()
s_sha = ""
entry = next((e for e in manifest["routes"] if e["id"] == stem), None)
if entry is not None:
    if r_sha != entry["route_sha256"]:
        sys.exit(f"ERROR: Tail2Drive route SHA-256 mismatch for {route_path}")
    src = entry.get("scenario_source")
    if src:
        s_path = t2d_root / src
        s_sha = hashlib.sha256(s_path.read_bytes()).hexdigest()
        if s_sha != entry["scenario_sha256"]:
            sys.exit(f"ERROR: Tail2Drive scenario source SHA-256 mismatch for {s_path}")
print(r_sha, s_sha or "-")
PY
)"
read -r ROUTE_SHA SCENARIO_SHA <<< "$SHA_OUT"
[ "$SCENARIO_SHA" = "-" ] && SCENARIO_SHA=""

SESSION_DIR="$(realpath -m "${2:-$REPO_ROOT/sessions/$(date +%Y%m%d_%H%M%S)_${ROUTE_STEM}}")"
if [ -e "$SESSION_DIR/result.json" ]; then
    echo "ERROR: $SESSION_DIR already has a result.json; use a fresh SESSION_DIR" >&2
    exit 1
fi

: "${GPU_RANK:=0}"
: "${CARLA_PORT:=20000}"
: "${TM_PORT:=$((CARLA_PORT + 20000))}"
: "${TM_SEED:=1}"
: "${CORNER_BLOCKED_S:=60}"
: "${PROBE_CONFIG:=$REPO_ROOT/reins/config.yaml}"
# Tail2Drive's standalone runtime removes Bench2Drive's 4000-tick cap.
PROBE_TICK_BUDGET=""
PROBE_TIMEOUT=604800

mkdir -p "$SESSION_DIR"
cp "$PROBE_CONFIG" "$SESSION_DIR/config.yaml"
if [ -n "${ACCESS:-}" ]; then
    case "$ACCESS" in
        privileged | sensors | dense) sed -i -E "s/^access:.*/access: $ACCESS/" "$SESSION_DIR/config.yaml" ;;
        *) echo "ERROR: ACCESS must be privileged, sensors or dense, got '$ACCESS'" >&2; exit 1 ;;
    esac
fi
if [ -n "${RECORD_CAMERA_EVERY:-}" ]; then
    [[ "$RECORD_CAMERA_EVERY" =~ ^[0-9]+$ ]] || { echo "ERROR: RECORD_CAMERA_EVERY must be a tick count" >&2; exit 1; }
    sed -i -E "s/^(\s*camera_every_n_ticks:)\s*[0-9]+/\1 $RECORD_CAMERA_EVERY/" "$SESSION_DIR/config.yaml"
fi
: "${SIM_RECORD:=1}"
RECORD_ARGS=()
[ "$SIM_RECORD" = "1" ] && RECORD_ARGS=(--record="$SESSION_DIR")
if [ "${GT_DENSE:-0}" = 1 ]; then
    sed -i -E "/^gt_dense:/,/^[a-z]/ s/^  enabled:.*/  enabled: true/" "$SESSION_DIR/config.yaml"
fi
if [ "${PRIV_EXTRAS:-0}" = 1 ]; then
    sed -i -E "/^privileged_extras:/,/^[a-z]/ s/^  enabled:.*/  enabled: true/" "$SESSION_DIR/config.yaml"
fi
if [ "${INFO_EXTRAS:-0}" = 1 ]; then
    sed -i -E "/^info_extras:/,/^[a-z]/ s/^  enabled:.*/  enabled: true/" "$SESSION_DIR/config.yaml"
fi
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
    [ -z "${MAP_SOURCES:-}" ] || map_set sources "[${MAP_SOURCES}]"
    [ -z "${MAP_FORMAT:-}" ] || map_set format "$MAP_FORMAT"
    [ -z "${MAP_GATE:-}" ] || map_set gate "$([ "$MAP_GATE" = 1 ] && echo true || echo false)"
    [ -z "${MAP_TRACKS:-}" ] || map_set track_every_ticks "$MAP_TRACKS"
    [ -z "${MAP_STOP_ZONES:-}" ] || map_set stop_zones "$([ "$MAP_STOP_ZONES" = 1 ] && echo true || echo false)"
    if [ "${MAP_LIDAR:-0}" = 1 ]; then
        export TFV6_LIDAR=1
        export TFV6_CAMERAS=1
    fi
    [ -z "${MAP_LIDAR:-}" ] || map_set lidar_refine "$([ "$MAP_LIDAR" = 1 ] && echo true || echo false)"
fi
if [ -n "${PID_LONG:-}" ]; then
    sed -i -E "s/^  long_mode: .*/  long_mode: $PID_LONG/" "$SESSION_DIR/config.yaml"
fi
if [ "${PID_PRESET:-}" = plus ]; then
    sed -i -E "s/^  launch_throttle: .*/  launch_throttle: 1.0/; s/^  speed_scale: .*/  speed_scale: 0.5/; \
               s/^  speed_offset: .*/  speed_offset: 1.2/; s/^  lookahead_min: .*/  lookahead_min: 2.2/; \
               s/^  cruise_brake_ratio: .*/  cruise_brake_ratio: 1.25/; s/^  cruise_brake: .*/  cruise_brake: 0.4/; \
               s/^  avoid_speed_band: .*/  avoid_speed_band: [5.0, 6.7]/" "$SESSION_DIR/config.yaml"
fi
if [ -n "${PID_LAUNCH_THROTTLE:-}" ]; then
    sed -i -E "s/^  launch_throttle: .*/  launch_throttle: $PID_LAUNCH_THROTTLE/" "$SESSION_DIR/config.yaml"
fi
if [ -n "${PID_MAX_THROTTLE:-}" ]; then
    sed -i -E "s/^  max_throttle: .*/  max_throttle: $PID_MAX_THROTTLE/" "$SESSION_DIR/config.yaml"
fi
if [ "${CODE_FULL_RES:-0}" = 1 ]; then
    sed -i -E "s/^  full_res_frames:.*/  full_res_frames: true/" "$SESSION_DIR/config.yaml"
fi

ACCESS_EFFECTIVE="$(awk '/^access:/{print $2}' "$SESSION_DIR/config.yaml")"
PROBE_ADDR="${PROBE_HOST:-$(awk '/^host:/{print $2}' "$PROBE_CONFIG")}:${PROBE_PORT:-$(awk '/^port:/{print $2}' "$PROBE_CONFIG")}"
cat > "$SESSION_DIR/session.json" <<EOF
{"benchmark": "tail2drive", "route": "$ROUTE_STEM", "routes": "$ROUTES",
 "route_sha256": "$ROUTE_SHA", "scenario_sha256": ${SCENARIO_SHA:+"$SCENARIO_SHA"}${SCENARIO_SHA:-null},
 "access": "$ACCESS_EFFECTIVE", "tm_seed": $TM_SEED, "blocked_timeout_s": $CORNER_BLOCKED_S,
 "carla_port": $CARLA_PORT, "probe_addr": "$PROBE_ADDR", "max_ticks": null,
 "sim_record": $SIM_RECORD,
 "camera_every_n_ticks": $(awk '/^ *camera_every_n_ticks:/{print $2}' "$SESSION_DIR/config.yaml"),
 "started": "$(date -Iseconds)",
 "repo_commit": "$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || cat "$REPO_ROOT/GIT_HEAD_SHA" 2>/dev/null || echo unknown)"}
EOF

echo "=== Tail2Drive probe session ==="
echo "    route:    $ROUTE_STEM ($ROUTES)"
echo "    access:   $ACCESS_EFFECTIVE"
echo "    seed:     $TM_SEED  (blocked timeout: ${CORNER_BLOCKED_S}s)"
echo "    session:  $SESSION_DIR"
echo "    connect:  python -m reins.client $PROBE_ADDR --wait 600 status"

CARLA_PID=""
EVAL_PID=""
TMP_XDG=""
cleanup() {
    local rc=$?
    if [ -n "$EVAL_PID" ]; then kill -9 "$EVAL_PID" 2>/dev/null || true; fi
    if [ -z "${CARLA_EXTERNAL:-}" ]; then
        if [ -n "$CARLA_PID" ]; then disown "$CARLA_PID" 2>/dev/null || true; fi
        pkill -9 -f "carla-rpc-port=$CARLA_PORT" 2>/dev/null || true
        if [ -n "$CARLA_PID" ]; then kill -9 "$CARLA_PID" 2>/dev/null || true; fi
    fi
    if [ -n "$TMP_XDG" ]; then rm -rf "$TMP_XDG" 2>/dev/null || true; fi
    exit "$rc"
}
trap cleanup EXIT

if [ -z "${VK_ICD_FILENAMES:-}" ]; then
    for _icd in /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json \
                /usr/share/vulkan/icd.d/nvidia_icd.x86_64.json /etc/vulkan/icd.d/nvidia_icd.x86_64.json; do
        [ -r "$_icd" ] && { export VK_ICD_FILENAMES="$_icd" VK_DRIVER_FILES="$_icd"; break; }
    done
    unset _icd
fi
export VK_LOADER_LAYERS_DISABLE="${VK_LOADER_LAYERS_DISABLE:-VK_LAYER_MESA_device_select}"
export NODEVICE_SELECT="${NODEVICE_SELECT:-1}"
if [ -z "${XDG_RUNTIME_DIR:-}" ]; then
    TMP_XDG="$(mktemp -d "${TMPDIR:-/tmp}/tail2drive-xdg.XXXXXXXX")"
    export XDG_RUNTIME_DIR="$TMP_XDG"
fi

if [ -z "${CARLA_EXTERNAL:-}" ]; then
    CARLA_HOME="${CARLA_RUN_DIR:-$SESSION_DIR/carla_home}"
    mkdir -p "$CARLA_HOME"
    if [ -n "${T2D_CARLA_BIN:-}" ]; then
        HOME="$CARLA_HOME" "$T2D_CARLA_BIN" CarlaUnreal -RenderOffScreen -nosound \
            -graphicsadapter="$GPU_RANK" \
            -carla-rpc-port="$CARLA_PORT" -carla-streaming-port="$((CARLA_PORT + 1))" \
            -quality-level="${T2D_CARLA_QUALITY:-Epic}" >"$SESSION_DIR/carla.log" 2>&1 &
    else
        HOME="$CARLA_HOME" "$T2D_CARLA_ROOT/CarlaUnreal.sh" -RenderOffScreen -nosound \
            -graphicsadapter="$GPU_RANK" \
            -carla-rpc-port="$CARLA_PORT" -carla-streaming-port="$((CARLA_PORT + 1))" \
            -quality-level="${T2D_CARLA_QUALITY:-Epic}" >"$SESSION_DIR/carla.log" 2>&1 &
    fi
    CARLA_PID=$!
fi

echo -n "    waiting for CARLA 1.0"
ready=0
for _ in $(seq 1 300); do
    if "$PY" - "$CARLA_PORT" <<'PY' 2>/dev/null
import sys, carla
client = carla.Client("localhost", int(sys.argv[1]))
client.set_timeout(5.0)
client.get_server_version()
PY
    then echo " ready."; ready=1; break; fi
    if [ -n "$CARLA_PID" ] && ! kill -0 "$CARLA_PID" 2>/dev/null; then
        echo " CARLA died (see $SESSION_DIR/carla.log)" >&2; exit 1
    fi
    echo -n "."; sleep 2
done
if [ "$ready" != "1" ]; then
    echo " timed out waiting for CARLA 1.0 on port $CARLA_PORT (see $SESSION_DIR/carla.log)" >&2
    exit 1
fi

# Build a clean PYTHONPATH without Bench2Drive or Fail2Drive shadowing Tail2Drive's runtime.
_t2d_keep=""
_t2d_rest="${PYTHONPATH:-}"
while [ -n "$_t2d_rest" ]; do
    _t2d_head="${_t2d_rest%%:*}"
    case "$_t2d_rest" in
        *:*) _t2d_rest="${_t2d_rest#*:}" ;;
        *)   _t2d_rest="" ;;
    esac
    case "$_t2d_head" in
        "" | "$REPO_ROOT" \
           | "$REPO_ROOT/third_party/Bench2Drive/leaderboard" | "$REPO_ROOT/third_party/Bench2Drive/scenario_runner" \
           | "$REPO_ROOT/third_party/fail2drive/leaderboard" | "$REPO_ROOT/third_party/fail2drive/scenario_runner") continue ;;
    esac
    _t2d_keep="${_t2d_keep:+$_t2d_keep:}$_t2d_head"
done
export PYTHONPATH="${T2D_CARLA_PY_SITE:+$T2D_CARLA_PY_SITE:}$REPO_ROOT:$CORNER_RUNTIME/leaderboard:$CORNER_RUNTIME/scenario_runner:$T2D_CARLA_ROOT/PythonAPI/carla:$TAIL2DRIVE_ROOT/scenarios:$TAIL2DRIVE_ROOT/gates${_t2d_keep:+:$_t2d_keep}"
unset _t2d_keep _t2d_rest _t2d_head

export TAIL2DRIVE_ROOT CORNER_RUNTIME CORNER_PACKS
export CARLA_ROOT="$T2D_CARLA_ROOT" CARLA_VERSION=1.0 CARLA_EXTERNAL_SERVER=1
export SCENARIO_RUNNER_ROOT="$CORNER_RUNTIME/scenario_runner"
export B2D_EXTRA_SCENARIO_DIRS="$TAIL2DRIVE_ROOT/scenarios"
export B2D_NO_FRONT_VEHICLES_IN_EGO_LANE=1
export IS_BENCH2DRIVE=1 DATAGEN=0
export SAVE_PATH="$SESSION_DIR" WORK_DIR="$CORNER_RUNTIME" ROUTES="$ROUTES"
export CORNER_SEED="$TM_SEED" CORNER_BLOCKED_S CORNER_TRACE=1 CORNER_SCORE_TRACE=1
export PROBE_PORT PROBE_HOST AGENT_MAX_TICKS PROBE_TICK_BUDGET 2>/dev/null || true

cd "$SESSION_DIR"
ln -sf evaluator.log "$SESSION_DIR/run.log"
CUDA_VISIBLE_DEVICES="$GPU_RANK" PYTHONUNBUFFERED=1 "$PY" -u -m reins.tail2drive_entry \
    "$CORNER_RUNTIME/leaderboard/leaderboard/leaderboard_evaluator.py" \
    --routes="$ROUTES" \
    --repetitions=1 \
    --track=SENSORS \
    --checkpoint="$SESSION_DIR/result.json" \
    --debug-checkpoint="$SESSION_DIR/live.txt" \
    --agent="$REPO_ROOT/reins/agent.py" \
    --agent-config="$SESSION_DIR/config.yaml" \
    --resume=False \
    --timeout="$PROBE_TIMEOUT" \
    --port="$CARLA_PORT" \
    --traffic-manager-port="$TM_PORT" \
    --traffic-manager-seed="$TM_SEED" \
    --gpu-rank="$GPU_RANK" ${RECORD_ARGS[@]+"${RECORD_ARGS[@]}"} >"$SESSION_DIR/evaluator.log" 2>&1 &
EVAL_PID=$!
echo "    evaluator running (log: $SESSION_DIR/evaluator.log)"

# Watch for normal completion (probe_done.json) or Tail2Drive's terminal monitor verdicts
# (contact=true or oracle.decided=true in corner_*.json -> stop 10 s later, matching run_gates.py).
done_since=""
stop_at=""
stop_reason=""
while kill -0 "$EVAL_PID" 2>/dev/null; do
    now=$(date +%s)
    if [ -f "$SESSION_DIR/probe_done.json" ]; then
        [ -z "$done_since" ] && done_since=$now
        if "$PY" -c "import json,sys; d=json.load(open('result.json')); sys.exit(0 if d.get('_checkpoint',{}).get('global_record') else 1)" 2>/dev/null \
            || [ $(( now - done_since )) -ge 120 ]; then
            sleep 5
            kill -9 "$EVAL_PID" 2>/dev/null || true
            break
        fi
    fi
    if [ -z "$stop_reason" ]; then
        verdict="$("$PY" - "$SESSION_DIR" <<'PY' 2>/dev/null || true
import glob, json, os, sys
for f in sorted(glob.glob(os.path.join(sys.argv[1], "corner_*.json"))):
    try:
        d = json.load(open(f))
    except (OSError, ValueError):
        continue
    if d.get("contact"):
        print("stopped_after_contact"); break
    if (d.get("oracle") or {}).get("decided"):
        print("stopped_decided"); break
PY
)"
        if [ -n "$verdict" ]; then
            stop_reason="$verdict"
            stop_at=$now
        fi
    fi
    if [ -n "$stop_at" ] && [ $(( now - stop_at )) -ge 10 ] && [ ! -f "$SESSION_DIR/probe_done.json" ]; then
        kill -TERM "$EVAL_PID" 2>/dev/null || true
        for _ in $(seq 1 30); do
            kill -0 "$EVAL_PID" 2>/dev/null || break
            sleep 1
        done
        kill -9 "$EVAL_PID" 2>/dev/null || true
        break
    fi
    sleep 1
done

eval_rc=0
wait "$EVAL_PID" 2>/dev/null || eval_rc=$?
EVAL_PID=""
if [ -n "$stop_reason" ] && [ ! -f "$SESSION_DIR/probe_done.json" ]; then
    FINAL_RC="$stop_reason"
else
    FINAL_RC="$eval_rc"
fi

echo "=== Tail2Drive session ended ($FINAL_RC) -> $SESSION_DIR"
FINALIZE_ARGS=("$SESSION_DIR" --t2d-root "$TAIL2DRIVE_ROOT" --route "$ROUTE_STEM" --rc "$FINAL_RC"
               --route-sha256 "$ROUTE_SHA" --seed "$TM_SEED" --blocked-s "$CORNER_BLOCKED_S")
[ -n "$SCENARIO_SHA" ] && FINALIZE_ARGS+=(--scenario-sha256 "$SCENARIO_SHA")
"$PY" -m reins.tail2drive_finalize "${FINALIZE_ARGS[@]}" || true
python3 "$REPO_ROOT/tools/t2d_score.py" "$SESSION_DIR" || true
