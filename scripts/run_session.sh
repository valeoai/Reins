#!/usr/bin/env bash
# Launch one probe session: a CARLA server + a leaderboard running the probe agent on ONE route.
# The sim pauses on its first tick and waits for commands on the probe socket.
#
#   bash scripts/run_session.sh <ROUTE | ROUTE_XML> [SESSION_DIR]
#   bash scripts/run_session.sh 2091                         # routes/bench2drive220/route_2091.xml
#   ACCESS=sensors bash scripts/run_session.sh 2091          # Bench2Drive-eligible sensors only
#   BENCHMARK=fail2drive bash scripts/run_session.sh Base_Animals_0075     # by route name
#   BENCHMARK=fail2drive bash scripts/run_session.sh 75                    # or by route id
#   BENCHMARK=longest6 bash scripts/run_session.sh 00                      # Longest6 v2 (00..35)
#   BENCHMARK=town13 bash scripts/run_session.sh 0                         # Town13 Val (0..19)
#
# Then drive it (after ~1-3 min of CARLA + route loading):
#   python -m reins.client --wait 600 status
#
# Blocks until the route ends. Artifacts land in SESSION_DIR (default sessions/<stamp>_route<id>/):
#   result.json (leaderboard scores), RouteScenario_<id>_rep0.log (CARLA recorder), commands.jsonl,
#   decisions.jsonl/.txt, score_events.jsonl, trajectory.jsonl, evaluator.log, carla.log, frames/,
#   camera_log/, config.yaml (snapshot), session.json (launch metadata).
#
# Env: BENCHMARK (bench2drive | fail2drive | longest6 | town13) selects the leaderboard, CARLA
#        build and where routes are resolved from. Never pool scores across benchmarks.
#      ACCESS (privileged | sensors | dense; default = the config's `access`)
#      CARLA_ROOT ($HOME/carla)  F2D_CARLA_ROOT ($HOME/f2d_carla)
#      GPU_RANK (0)  CARLA_PORT (20000)  TM_PORT (CARLA_PORT+20000)
#      TM_SEED (0)  PROBE_CONFIG (reins/config.yaml)  PROBE_PORT / PROBE_HOST (from config)
#      CARLA_EXTERNAL=1 to reuse an already-running CARLA server on CARLA_PORT
#      AGENT_MAX_TICKS (bench2drive: 4000 = the stock 200 s route budget. fail2drive: unset =
#        stock, which has no tick cap at all. Setting it on either makes scores non-standard.)
#      SIM_RECORD (1): CARLA recorder log of the whole simulation into SESSION_DIR; 0 turns it off
#      RECORD_CAMERA_EVERY (config value): log the record.camera_id frame every N ticks to camera_log/
#      MAP_FIRST=1 + MAP_PERCEPTION_ADDR, MAP_SOURCES, MAP_FORMAT, MAP_GATE, MAP_TRACKS, MAP_STOP_ZONES, MAP_LIDAR:
#        the map-first keys of config text_map (reins.run --config map and map-lidar set them; MAP_LIDAR=1 = lidar_refine: true)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROUTE_ARG="${1:?usage: run_session.sh <ROUTE_ID | ROUTE_XML> [SESSION_DIR]}"

export BENCHMARK="${BENCHMARK:-bench2drive}"
if [ -z "${LEADERBOARD_ROOT:-}" ] || [ "${PROBE_BENCHMARK_ACTIVE:-}" != "$BENCHMARK" ]; then
    # shellcheck disable=SC1091
    source "$REPO_ROOT/scripts/env.sh"
fi

F2D_SPLIT="$REPO_ROOT/third_party/fail2drive/fail2drive_split"
L6_SPLIT="$REPO_ROOT/third_party/lead/data/benchmark_routes/longest6"
T13_SPLIT="$REPO_ROOT/third_party/lead/data/benchmark_routes/Town13"
if [ -f "$ROUTE_ARG" ]; then
    ROUTES="$(realpath "$ROUTE_ARG")"   # the leaderboard crashes on relative route paths
elif [ "$BENCHMARK" = fail2drive ]; then
    # Fail2Drive ships one XML per route, named <Split>_<Scenario>_<id>.xml with <id> a unique
    # zero-padded 4-digit number that is also the route id inside the XML. Accept either form.
    if [ -f "$F2D_SPLIT/$ROUTE_ARG.xml" ]; then
        ROUTES="$F2D_SPLIT/$ROUTE_ARG.xml"
    elif [[ "$ROUTE_ARG" =~ ^[0-9]+$ ]]; then
        ROUTE_NUM="$(printf '%04d' "$((10#$ROUTE_ARG))")"
        matches=("$F2D_SPLIT"/*_"$ROUTE_NUM".xml)
        if [ "${#matches[@]}" -eq 1 ] && [ -f "${matches[0]}" ]; then
            ROUTES="${matches[0]}"
        else
            echo "ERROR: no Fail2Drive route with id $ROUTE_NUM" >&2
            exit 1
        fi
    else
        echo "ERROR: no Fail2Drive route '$ROUTE_ARG' (expected a name like Base_Animals_0075, a" >&2
        echo "       route id like 75, or a path to an XML). See $F2D_SPLIT/" >&2
        exit 1
    fi
elif [ "$BENCHMARK" = longest6 ]; then
    if [[ "$ROUTE_ARG" =~ ^[0-9]+$ ]]; then
        ROUTES="$L6_SPLIT/$(printf '%02d' "$((10#$ROUTE_ARG))").xml"
        [ -f "$ROUTES" ] || { echo "ERROR: no Longest6 v2 route '$ROUTE_ARG' at $ROUTES (run scripts/setup_leaderboard2.sh)" >&2; exit 1; }
    else
        echo "ERROR: no Longest6 v2 route '$ROUTE_ARG' (expected 00..35 or a path to an XML)" >&2
        exit 1
    fi
elif [ "$BENCHMARK" = town13 ]; then
    if [[ "$ROUTE_ARG" =~ ^[0-9]+$ ]]; then
        ROUTES="$T13_SPLIT/$((10#$ROUTE_ARG)).xml"
        [ -f "$ROUTES" ] || { echo "ERROR: no Town13 Val route '$ROUTE_ARG' at $ROUTES (run scripts/setup_leaderboard2.sh)" >&2; exit 1; }
    else
        echo "ERROR: no Town13 Val route '$ROUTE_ARG' (expected 0..19 or a path to an XML)" >&2
        exit 1
    fi
elif [[ "$ROUTE_ARG" =~ ^[0-9]+$ ]]; then
    ROUTES="$REPO_ROOT/routes/bench2drive220/route_${ROUTE_ARG}.xml"
    [ -f "$ROUTES" ] || { echo "ERROR: no route file $ROUTES (run scripts/setup_bench2drive.sh)" >&2; exit 1; }
else
    echo "ERROR: $ROUTE_ARG is neither a route id nor an XML file" >&2
    exit 1
fi
ROUTE_STEM="$(basename "$ROUTES" .xml)"
SESSION_DIR="$(realpath -m "${2:-$REPO_ROOT/sessions/$(date +%Y%m%d_%H%M%S)_${ROUTE_STEM}}")"

if [ -e "$SESSION_DIR/result.json" ]; then
    # The leaderboard resume logic would silently SKIP driving a route already recorded here.
    echo "ERROR: $SESSION_DIR already has a result.json; use a fresh SESSION_DIR" >&2
    exit 1
fi

: "${GPU_RANK:=0}"
: "${CARLA_PORT:=20000}"
: "${TM_PORT:=$((CARLA_PORT + 20000))}"
: "${TM_SEED:=0}"
: "${PROBE_CONFIG:=$REPO_ROOT/reins/config.yaml}"
for _v in GPU_RANK CARLA_PORT TM_PORT TM_SEED; do
    [[ "${!_v}" =~ ^[0-9]+$ ]] || { echo "ERROR: $_v must be a non-negative integer, got '${!_v}'" >&2; exit 1; }
done
if [ -n "${AGENT_MAX_TICKS:-}" ]; then
    [[ "$AGENT_MAX_TICKS" =~ ^[0-9]+$ ]] || { echo "ERROR: AGENT_MAX_TICKS must be a non-negative integer, got '$AGENT_MAX_TICKS'" >&2; exit 1; }
fi
# The stock tick budget of THIS benchmark, for the daemon's `status.ticks_left` display only:
# Bench2Drive's leaderboard caps a route at 4000 ticks, Fail2Drive's does not cap at all.
# AGENT_MAX_TICKS, when set, overrides both the leaderboard's cap and this display.
case "$BENCHMARK" in bench2drive) PROBE_TICK_BUDGET=4000 ;; *) PROBE_TICK_BUDGET="" ;; esac
export PROBE_PORT PROBE_HOST AGENT_MAX_TICKS PROBE_TICK_BUDGET 2>/dev/null || true
# Effectively disables the leaderboard's wall-clock watchdogs (agent, sim and client timeouts all
# ride --timeout): they exist to kill hung agents, and this agent waits for commands on purpose.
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
[[ "$SIM_RECORD" =~ ^[01]$ ]] || { echo "ERROR: SIM_RECORD must be 0 or 1, got '$SIM_RECORD'" >&2; exit 1; }
RECORD_ARGS=()
[ "$SIM_RECORD" = "1" ] && RECORD_ARGS=(--record="$SESSION_DIR")
# CODE_FULL_RES=1: also write native-resolution frames for the driver's scripts
# GT_DENSE=1: on a privileged session, also write GT depth + instance arrays. The dense track turns them on by itself.
if [ "${GT_DENSE:-0}" = 1 ]; then
    sed -i -E "/^gt_dense:/,/^[a-z]/ s/^  enabled:.*/  enabled: true/" "$SESSION_DIR/config.yaml"
fi
# PRIV_EXTRAS=1: privileged extras (actor behaviours, rules, scenarios, predict / plan_check)
if [ "${PRIV_EXTRAS:-0}" = 1 ]; then
    sed -i -E "/^privileged_extras:/,/^[a-z]/ s/^  enabled:.*/  enabled: true/" "$SESSION_DIR/config.yaml"
fi
# INFO_EXTRAS=1: camera tracks get rules text, predict / plan_check on their own obstacles
if [ "${INFO_EXTRAS:-0}" = 1 ]; then
    sed -i -E "/^info_extras:/,/^[a-z]/ s/^  enabled:.*/  enabled: true/" "$SESSION_DIR/config.yaml"
fi
# MAP_FIRST=1: map-first sessions (config text_map). The daemon calls the perception service at
# MAP_PERCEPTION_ADDR itself and gives the driver a draft text map with every percept.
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
    # MAP_LIDAR=1 (reins.run --config map-lidar; implies TFV6_LIDAR=1 and TFV6_CAMERAS=1): check the draft against the LiDAR
    if [ "${MAP_LIDAR:-0}" = 1 ]; then
        export TFV6_LIDAR=1
        export TFV6_CAMERAS=1
    fi
    [ -z "${MAP_LIDAR:-}" ] || map_set lidar_refine "$([ "$MAP_LIDAR" = 1 ] && echo true || echo false)"
fi
# PID_LONG / PID_MAX_THROTTLE: the plan controller's longitudinal setting (tools/controller_model.json)
if [ -n "${PID_LONG:-}" ]; then
    [[ "$PID_LONG" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "ERROR: invalid PID_LONG '$PID_LONG'" >&2; exit 1; }
    sed -i -E "s/^  long_mode: .*/  long_mode: $PID_LONG/" "$SESSION_DIR/config.yaml"
fi
# PID_PRESET=plus: the Privileged+ controller (launch boost, adaptive steering with tighter lookahead,
# graded braking at cruise), as measured into tools/controller_model.json row "plus". Individual PID_*
# switches below still apply on top.
if [ "${PID_PRESET:-}" = plus ]; then
    sed -i -E "s/^  launch_throttle: .*/  launch_throttle: 1.0/; s/^  speed_scale: .*/  speed_scale: 0.5/; \
               s/^  speed_offset: .*/  speed_offset: 1.2/; s/^  lookahead_min: .*/  lookahead_min: 2.2/; \
               s/^  cruise_brake_ratio: .*/  cruise_brake_ratio: 1.25/; s/^  cruise_brake: .*/  cruise_brake: 0.4/; \
               s/^  avoid_speed_band: .*/  avoid_speed_band: [5.0, 6.7]/" "$SESSION_DIR/config.yaml"
fi
if [ -n "${PID_LAUNCH_THROTTLE:-}" ]; then
    [[ "$PID_LAUNCH_THROTTLE" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "ERROR: invalid PID_LAUNCH_THROTTLE '$PID_LAUNCH_THROTTLE'" >&2; exit 1; }
    sed -i -E "s/^  launch_throttle: .*/  launch_throttle: $PID_LAUNCH_THROTTLE/" "$SESSION_DIR/config.yaml"
fi
if [ -n "${PID_MAX_THROTTLE:-}" ]; then
    [[ "$PID_MAX_THROTTLE" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "ERROR: invalid PID_MAX_THROTTLE '$PID_MAX_THROTTLE'" >&2; exit 1; }
    sed -i -E "s/^  max_throttle: .*/  max_throttle: $PID_MAX_THROTTLE/" "$SESSION_DIR/config.yaml"
fi
if [ "${CODE_FULL_RES:-0}" = 1 ]; then
    sed -i -E "s/^  full_res_frames:.*/  full_res_frames: true/" "$SESSION_DIR/config.yaml"
fi
ACCESS_EFFECTIVE="$(awk '/^access:/{print $2; exit}' "$SESSION_DIR/config.yaml")"
PROBE_ADDR="${PROBE_HOST:-$(awk '/^host:/{print $2; exit}' "$PROBE_CONFIG")}:${PROBE_PORT:-$(awk '/^port:/{print $2; exit}' "$PROBE_CONFIG")}"
CAM_EVERY="$(awk '/^ *camera_every_n_ticks:/{print $2; exit}' "$SESSION_DIR/config.yaml")"
REPO_COMMIT="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || cat "$REPO_ROOT/GIT_HEAD_SHA" 2>/dev/null || echo unknown)"
MAX_TICKS_RAW="${AGENT_MAX_TICKS:-${PROBE_TICK_BUDGET:-}}"
python3 - "$SESSION_DIR/session.json" "$BENCHMARK" "$ROUTE_STEM" "$ROUTES" "$ACCESS_EFFECTIVE" \
    "$TM_SEED" "$CARLA_PORT" "$PROBE_ADDR" "$MAX_TICKS_RAW" "$SIM_RECORD" "$CAM_EVERY" \
    "$(date -Iseconds)" "$REPO_COMMIT" <<'PY'
import json, sys
(out, bench, route, routes, access, tm_seed, carla_port, probe_addr,
 max_ticks, sim_record, cam_every, started, commit) = sys.argv[1:]
doc = {
    "benchmark": bench,
    "route": route,
    "routes": routes,
    "access": access,
    "tm_seed": int(tm_seed, 10),
    "carla_port": int(carla_port, 10),
    "probe_addr": probe_addr,
    "max_ticks": int(max_ticks, 10) if max_ticks else None,
    "sim_record": int(sim_record, 10),
    "camera_every_n_ticks": int(cam_every, 10) if cam_every else 0,
    "started": started,
    "repo_commit": commit,
}
with open(out, "w") as f:
    json.dump(doc, f)
    f.write("\n")
PY

echo "=== CARLA probe session ==="
echo "    bench:    $BENCHMARK"
echo "    route:    $ROUTES"
echo "    access:   $ACCESS_EFFECTIVE"
echo "    session:  $SESSION_DIR"
echo "    connect:  python -m reins.client $PROBE_ADDR --wait 600 status"

CARLA_PID=""
EVAL_PID=""
cleanup() {
    # Every command is guarded: under `set -e` a failing kill here would make a successful session
    # exit non-zero.
    local rc=$?
    if [ -n "$EVAL_PID" ]; then kill -9 "$EVAL_PID" 2>/dev/null || true; fi
    if [ -z "${CARLA_EXTERNAL:-}" ]; then
        # CarlaUE4.sh is a wrapper: kill the real binary by its unique RPC port too, or it keeps the GPU.
        if [ -n "$CARLA_PID" ]; then disown "$CARLA_PID" 2>/dev/null || true; fi   # no "Killed" job notice
        pkill -9 -u "$(id -u)" -f "carla-rpc-port=${CARLA_PORT}([[:space:]]|$)" 2>/dev/null || true
        if [ -n "$CARLA_PID" ]; then kill -9 "$CARLA_PID" 2>/dev/null || true; fi
    fi
    exit "$rc"
}
trap cleanup EXIT

if [ -z "${CARLA_EXTERNAL:-}" ]; then
    "$CARLA_ROOT/CarlaUE4.sh" -RenderOffScreen -nosound -graphicsadapter="$GPU_RANK" \
        -carla-rpc-port="$CARLA_PORT" >"$SESSION_DIR/carla.log" 2>&1 &
    CARLA_PID=$!
fi

echo -n "    waiting for CARLA"
ready=0
for _ in $(seq 1 90); do
    if python - "$CARLA_PORT" <<'PY' 2>/dev/null
import sys, carla
client = carla.Client("localhost", int(sys.argv[1]))
client.set_timeout(2.0)
client.get_server_version()
PY
    then echo " ready."; ready=1; break; fi
    if [ -n "$CARLA_PID" ] && ! kill -0 "$CARLA_PID" 2>/dev/null; then
        echo " CARLA died (see $SESSION_DIR/carla.log)"; exit 1
    fi
    echo -n "."; sleep 2
done
if [ "$ready" -ne 1 ]; then
    echo " timed out (see $SESSION_DIR/carla.log)" >&2
    exit 1
fi

cd "$SESSION_DIR"
# Preserve inherited CUDA_VISIBLE_DEVICES when set; when single-GPU masked, pass --gpu-rank=0.
EFFECTIVE_CUDA="${CUDA_VISIBLE_DEVICES:-$GPU_RANK}"
if [[ "$EFFECTIVE_CUDA" == *,* ]]; then
    EVAL_GPU_RANK="$GPU_RANK"
else
    EVAL_GPU_RANK=0
fi
# PYTHONUNBUFFERED: evaluator.log is a redirect, so python fully buffers it. Bench2Drive's fork
# passes flush=True on every print and Fail2Drive's does not, which left the F2D log empty for
# minutes at a time -- exactly while a slow Town13 load is the thing you want to watch.
GPU_RANK_ARGS=()
case "$BENCHMARK" in
    bench2drive|fail2drive) GPU_RANK_ARGS=(--gpu-rank="$EVAL_GPU_RANK") ;;
esac
CUDA_VISIBLE_DEVICES="$EFFECTIVE_CUDA" PYTHONUNBUFFERED=1 python "$LEADERBOARD_ROOT/leaderboard/leaderboard_evaluator.py" \
    --routes="$ROUTES" \
    --repetitions=1 \
    --track=SENSORS \
    --checkpoint="$SESSION_DIR/result.json" \
    --agent="$REPO_ROOT/reins/agent.py" \
    --agent-config="$SESSION_DIR/config.yaml" \
    --resume=False \
    --timeout="$PROBE_TIMEOUT" \
    --port="$CARLA_PORT" \
    --traffic-manager-port="$TM_PORT" \
    --traffic-manager-seed="$TM_SEED" \
    ${GPU_RANK_ARGS[@]+"${GPU_RANK_ARGS[@]}"} ${RECORD_ARGS[@]+"${RECORD_ARGS[@]}"} >"$SESSION_DIR/evaluator.log" 2>&1 &
EVAL_PID=$!
echo "    evaluator running (log: $SESSION_DIR/evaluator.log)"

# The evaluator can hang in teardown AFTER scores are written (it then ignores SIGINT). Once the
# agent has been destroyed, give it up to 120 s to write the global record, then kill it.
done_since=""
killed_after_record=0
while kill -0 "$EVAL_PID" 2>/dev/null; do
    if [ -f "$SESSION_DIR/probe_done.json" ]; then
        [ -z "$done_since" ] && done_since=$(date +%s)
        if python3 -c "import json,sys; d=json.load(open('result.json')); sys.exit(0 if d.get('_checkpoint',{}).get('global_record') else 1)" 2>/dev/null; then
            killed_after_record=1
            sleep 5
            kill -9 "$EVAL_PID" 2>/dev/null || true
            break
        elif [ $(( $(date +%s) - done_since )) -ge 120 ]; then
            sleep 5
            kill -9 "$EVAL_PID" 2>/dev/null || true
            break
        fi
    fi
    sleep 5
done
eval_rc=0
wait "$EVAL_PID" 2>/dev/null || eval_rc=$?
EVAL_PID=""
if [ "$killed_after_record" -eq 1 ]; then
    eval_rc=0
fi

echo "=== probe session ended -> $SESSION_DIR"
python3 "$REPO_ROOT/tools/summarize_results.py" "$SESSION_DIR" || true
exit "$eval_rc"
