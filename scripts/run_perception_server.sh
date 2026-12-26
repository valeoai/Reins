#!/usr/bin/env bash
# Start the perception tools the agent's scripts may call (configs depseg and bev). Blocks; run it in
# the background, one per GPU you drive on.
#
#   bash scripts/run_perception_server.sh          # Depth Pro 2 + SAM 3 on :8795        (config depseg)
#   BEV=1 bash scripts/run_perception_server.sh    # + the BEV segmentation service, forwarded as /scene (config bev)
#   SCENE_ADDR=127.0.0.1:8785 bash scripts/run_perception_server.sh   # /scene forwarded to a running service
#                                                  # (FlexFuser on AlpaSim: docs/ALPASIM.md)
#
# Env: PERCEPTION_PORT (8795)  PERCEPTION_HOST (127.0.0.1)  PERCEPTION_DEVICE (cuda:0)
#      PERCEPTION_SEGMENT_DEVICE (PERCEPTION_DEVICE): SAM 3 on its own GPU, for cards under ~16 GB
#      DEPTH_PRESET (depthpro2-h)  BEV_PORT (8785)
#      BEV_CHECKPOINT (third_party/lead/outputs/checkpoints/visiononly_resnet34): LEAD's noradar_resnet34 for --config map-lidar
# The agent reaches it through REINS_PERCEPTION_ADDR (default 127.0.0.1:8795) and nothing else.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEV="${PERCEPTION_DEVICE:-cuda:0}"
PY="${PERCEPTION_PY:-$REPO_ROOT/.venv-perception/bin/python}"
[ -x "$PY" ] || { echo "ERROR: run scripts/setup_perception.sh first" >&2; exit 1; }
BEV_PID=""
PERC_PID=""
trap 'kill "${PERC_PID:-}" "${BEV_PID:-}" 2>/dev/null || true' INT TERM EXIT
TFV6_ARGS=()
if [ "${BEV:-0}" = 1 ]; then
    BPY="$REPO_ROOT/.venv-bev/bin/python"
    [ -x "$BPY" ] || { echo "ERROR: run scripts/setup_bev.sh first" >&2; exit 1; }
    TFV6_CKPT="${BEV_CHECKPOINT:-${TFV6_CHECKPOINT:-$REPO_ROOT/third_party/lead/outputs/checkpoints/visiononly_resnet34}}"
    env -u LD_LIBRARY_PATH PYTHONPATH="$REPO_ROOT/third_party/lead" \
        "$BPY" "$REPO_ROOT/reins/tfv6_server.py" \
        --checkpoint "$TFV6_CKPT" \
        --host 127.0.0.1 --port "${BEV_PORT:-8785}" --device "$DEV" &
    BEV_PID=$!
    TFV6_ARGS=(--tfv6-addr "127.0.0.1:${BEV_PORT:-8785}")
elif [ -n "${SCENE_ADDR:-}" ]; then
    TFV6_ARGS=(--tfv6-addr "$SCENE_ADDR")
fi
"$PY" "$REPO_ROOT/reins/perception_server.py" --port "${PERCEPTION_PORT:-8795}" \
    --host "${PERCEPTION_HOST:-127.0.0.1}" ${PERCEPTION_SEGMENT_DEVICE:+--segment-device "$PERCEPTION_SEGMENT_DEVICE"} \
    --device "$DEV" --backend strong --depth-preset "${DEPTH_PRESET:-depthpro2-h}" \
    "${TFV6_ARGS[@]}" &
PERC_PID=$!
wait "$PERC_PID"
