#!/usr/bin/env bash
# Drive a route list with Reins + a local open-weights model (docs/OPEN_MODELS.md), several lanes in parallel on one machine.
# Each lane has its own vLLM endpoint, CARLA GPU, CARLA port and probe port, and pulls routes from a shared
# queue (atomic mkdir claims), so lanes stay busy. Routes that already have result.json are skipped.
#
#   run_lanes.sh <routes.txt> <out_dir> [config=cam] [benchmark=bench2drive]
#
# Lanes: LANES="port:gpu ..." (vLLM port : CARLA GPU), default "8000:6 8001:6 8002:7".
set -uo pipefail
ROUTES=$(realpath "$1"); OUT=$(realpath -m "$2"); CONFIG=${3:-cam}; BENCH=${4:-bench2drive}  # absolute: runs cd into the repo
MODEL=${MODEL:-qwen3.8-27b}
PERCEPTION_ADDR=${PERCEPTION_ADDR:-127.0.0.1:8795}   # configs depseg, bev
EXTRA_ARGS=${EXTRA_ARGS:-}   # more reins run flags, e.g. "--guarded-cruise --guard-mode decision --max-context 95000"
UNKNOWN_TOOLS=${UNKNOWN_TOOLS:-end}   # end (paper protocol) or error (variant; see reins run --help)
LANES=${LANES:-"8000:6 8001:6 8002:7"}
REINS=${REINS:-$(cd "$(dirname "$0")/.." && pwd)}
export CARLA_ROOT=${CARLA_ROOT:-$HOME/carla}
# On some machines Vulkan lists llvmpipe as device 1, so CARLA's -graphicsadapter=N lands on CUDA GPU N-1 (i.e.
# on a vLLM GPU). Load only the NVIDIA ICD so Vulkan and CUDA indexes agree.
export VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-/etc/vulkan/icd.d/nvidia_icd.json}
mkdir -p "$OUT/claims" "$OUT/sessions" "$OUT/logs"
mapfile -t ROUTE_IDS < <(sed 's/#.*//' "$ROUTES" | awk 'NF{print $1}')

lane() {
    local idx=$1 vport=$2 gpu=$3
    local cport=$((20000 + 20 * idx)) pport=$((18900 + idx))
    for r in "${ROUTE_IDS[@]}"; do
        ls "$OUT"/sessions/*_route_"${r}"_"$CONFIG"/result.json >/dev/null 2>&1 && continue
        mkdir "$OUT/claims/$r" 2>/dev/null || continue
        echo "$(date -Is) lane$idx vllm:$vport gpu:$gpu route $r" | tee -a "$OUT/logs/lanes.log"
        sess="$OUT/sessions/$(date +%Y%m%d_%H%M%S)_route_${r}_${CONFIG}"
        (cd "$REINS" && REINS_OPENAI_BASE_URL="http://127.0.0.1:$vport/v1" .venv/bin/reins run "$r" \
            --agent qwen --model "$MODEL" --unknown-tools "$UNKNOWN_TOOLS" --config "$CONFIG" --benchmark "$BENCH" --perception-addr "$PERCEPTION_ADDR" $EXTRA_ARGS --session "$sess" \
            --gpu "$gpu" --carla-port "$cport" --probe-port "$pport") > "$OUT/logs/route_${r}.log" 2>&1
        rc=$?
        bash "$REINS/scripts/clean_carla.sh" "$cport" >/dev/null 2>&1
        [ -f "$sess/result.json" ] || rmdir "$OUT/claims/$r" 2>/dev/null  # infra failure: leave for a rerun
        echo "$(date -Is) lane$idx route $r rc=$rc result=$([ -f "$sess/result.json" ] && echo yes || echo NO)" | tee -a "$OUT/logs/lanes.log"
    done
}

i=${LANE_OFFSET:-0}   # offset lane indexes (ports) when adding lanes to a running queue
for spec in $LANES; do
    lane "$i" "${spec%%:*}" "${spec##*:}" &
    i=$((i + 1))
done
wait
echo "all lanes done: $OUT"
