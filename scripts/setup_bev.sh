#!/usr/bin/env bash
# The BEV segmentation service (config bev): TransFuser v6 vision-only (LEAD), used as a perception
# tool only -- its boxes and bird's-eye map, never its plan (reins/tfv6_server.py).
#
#   bash scripts/setup_bev.sh            # -> third_party/lead, .venv-bev, the vision-only checkpoint
#
# Needs a CUDA GPU and git-lfs. The checkpoint is LEAD's vision-only ResNet-34 (91.6 DS on Bench2Drive,
# https://huggingface.co/ln2697/tfv6/tree/main/visiononly_resnet34).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP="$REPO_ROOT/third_party"
# TODO(release): reins/tfv6_server.py imports the module layout of the LEAD revision the paper used.
# Pin a public LEAD commit here once the service is ported to it (see README, "Known gaps").
: "${LEAD_REPO:=https://github.com/kesai-labs/lead.git}"
: "${LEAD_COMMIT:=}"
V="$REPO_ROOT/.venv-bev"
[ -d "$TP/lead" ] || git clone "$LEAD_REPO" "$TP/lead"
[ -z "$LEAD_COMMIT" ] || git -C "$TP/lead" checkout -q "$LEAD_COMMIT"
uv python install 3.10
[ -x "$V/bin/python" ] || uv venv --python 3.10 "$V"
(cd "$TP/lead" && VIRTUAL_ENV="$V" uv sync --active)
CK="$TP/lead/outputs/checkpoints/visiononly_resnet34"
if [ ! -f "$CK/config.json" ]; then
    uv pip install --python "$V/bin/python" huggingface_hub >/dev/null
    "$V/bin/python" -c "from huggingface_hub import snapshot_download as s; s('ln2697/tfv6', allow_patterns=['visiononly_resnet34/*'], local_dir='$TP/lead/outputs/checkpoints')"
fi
echo "BEV segmentation service ready: checkpoint $CK"
