#!/usr/bin/env bash
# The BEV segmentation service (config bev): TransFuser v6 vision-only from LEAD, used as a perception
# tool only -- its boxes and bird's-eye map, never its plan (reins/tfv6_server.py).
#
#   bash scripts/setup_bev.sh            # -> third_party/lead, .venv-bev, the vision-only checkpoint
#   bash scripts/setup_bev.sh --lidar    # also download noradar_resnet34 (for --config map-lidar)
#
# Pinned to what the paper ran, both verified identical to the paper's setup (same boxes and maps on
# 10 captured frames; byte-identical weights):
#   LEAD  https://github.com/kesai-labs/lead  branch cvpr2026 @ 730bc1a2
#   ckpt  https://huggingface.co/ln2697/tfv6  visiononly_resnet34 @ 2b3173e7 (91.6 DS on Bench2Drive)
set -euo pipefail
WITH_LIDAR=0
for arg in "$@"; do
    case "$arg" in
        --lidar) WITH_LIDAR=1 ;;
        *) echo "usage: bash scripts/setup_bev.sh [--lidar]" >&2; exit 2 ;;
    esac
done
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP="$REPO_ROOT/third_party"
: "${LEAD_COMMIT:=730bc1a2f44d5f28312dd55f0ca958e94a24c038}"
: "${TFV6_REVISION:=2b3173e7af78392d4472c53cf2e1c2b003b53105}"
: "${CARLA_ROOT:=$HOME/carla}"
V="$REPO_ROOT/.venv-bev"
if [ ! -d "$TP/lead/.git" ]; then
    git clone --branch cvpr2026 https://github.com/kesai-labs/lead.git "$TP/lead"
fi
git -C "$TP/lead" checkout -q "$LEAD_COMMIT"
# LEAD imports CARLA's PythonAPI (its `agents` package) from 3rd_party/CARLA_0915.
[ -x "$CARLA_ROOT/CarlaUE4.sh" ] || { echo "ERROR: no CARLA at CARLA_ROOT=$CARLA_ROOT (scripts/setup_carla.sh)" >&2; exit 1; }
mkdir -p "$TP/lead/3rd_party"
ln -sfn "$CARLA_ROOT" "$TP/lead/3rd_party/CARLA_0915"
uv python install 3.10
[ -x "$V/bin/python" ] || uv venv --python 3.10 "$V"
(cd "$TP/lead" && VIRTUAL_ENV="$V" uv sync --active)
CK="$TP/lead/outputs/checkpoints/visiononly_resnet34"
if [ ! -f "$CK/model_0030_0.pth" ] || [ ! -f "$CK/model_0030_1.pth" ] || [ ! -f "$CK/model_0030_2.pth" ]; then
    uv pip install --python "$V/bin/python" huggingface_hub >/dev/null
    TFV6_REVISION="$TFV6_REVISION" TP="$TP" "$V/bin/python" -c "import os; from huggingface_hub import snapshot_download as s; s('ln2697/tfv6', revision=os.environ['TFV6_REVISION'], allow_patterns=['visiononly_resnet34/*'], local_dir=os.path.join(os.environ['TP'], 'lead/outputs/checkpoints'))"
fi
(cd "$CK" && sha256sum -c - <<'SUMS'
f78abb8f4abc20d9cad6e4a06bcdc013f65e60b64235db192bfcf5d41a5f5fbd  model_0030_0.pth
ad4e36f4371a1dfb063b412de39927bb1b929c6e38e1438b960e76b629fc8bd8  model_0030_1.pth
2fc6cf012f6278e76a5ee7f6e3ca62137208a6d573e5bcd61e376315cf947500  model_0030_2.pth
SUMS
)
if [ "$WITH_LIDAR" = 1 ]; then
    CK_LIDAR="$TP/lead/outputs/checkpoints/noradar_resnet34"
    if [ ! -f "$CK_LIDAR/model_0030_0.pth" ]; then
        uv pip install --python "$V/bin/python" huggingface_hub >/dev/null
        "$V/bin/python" -c "from huggingface_hub import snapshot_download as s; s('ln2697/tfv6', revision='$TFV6_REVISION', allow_patterns=['noradar_resnet34/*'], local_dir='$TP/lead/outputs/checkpoints')"
    fi
    echo "BEV LiDAR checkpoint ready: $CK_LIDAR"
    CK_REGNET="$TP/lead/outputs/checkpoints/tfv6_regnety032"
    if [ ! -f "$CK_REGNET/model_0030_2.pth" ]; then
        uv pip install --python "$V/bin/python" huggingface_hub >/dev/null
        "$V/bin/python" -c "from huggingface_hub import snapshot_download as s; s('ln2697/tfv6', revision='$TFV6_REVISION', allow_patterns=['tfv6_regnety032/*'], local_dir='$TP/lead/outputs/checkpoints')"
    fi
    echo "Full LiDAR+Radar TFv6 ready: $CK_REGNET"
fi
echo "BEV segmentation service ready: checkpoint $CK"
