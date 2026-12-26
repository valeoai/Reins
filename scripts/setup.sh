#!/usr/bin/env bash
# Install everything Reins needs on one Linux machine with an NVIDIA GPU. Idempotent.
#
#   bash scripts/setup.sh              # simulator + Bench2Drive + the daemon's Python env  (config cam, gt)
#   bash scripts/setup.sh --perception # + Depth Pro 2 and SAM 3                            (config depseg)
#   bash scripts/setup.sh --bev        # + the BEV segmentation service (TransFuser v6)       (config bev)
#   bash scripts/setup.sh --fail2drive   # + the Fail2Drive CARLA build and its assets
#   bash scripts/setup.sh --tail2drive   # + Tail2Drive (requires CARLA 1.0 + AdditionalMaps 1.0)
#   bash scripts/setup.sh --leaderboard2 # + CARLA Leaderboard 2.0 (Longest6 v2 + Town13 Val)
#
# Env: CARLA_ROOT ($HOME/carla), F2D_CARLA_ROOT ($HOME/f2d_carla). Needs uv (https://docs.astral.sh/uv/),
# git, wget, ~40 GB of disk. Then: `reins doctor`.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
is_carla() { [ -x "$1/CarlaUE4.sh" ] && ls "$1"/PythonAPI/carla/dist/carla-0.9.15-*.whl >/dev/null 2>&1; }
if [ -z "${CARLA_ROOT:-}" ]; then
    # Reuse an existing CARLA 0.9.15 rather than downloading another 20 GB.
    while IFS= read -r -d '' c; do
        if is_carla "$(dirname "$c")"; then
            CARLA_ROOT="$(dirname "$c")"
            echo "==> found CARLA 0.9.15 at $CARLA_ROOT"
            break
        fi
    done < <(find "$HOME" /opt /workspace /data -maxdepth 4 -name CarlaUE4.sh -print0 2>/dev/null || true)
fi
export CARLA_ROOT="${CARLA_ROOT:-$HOME/carla}"
command -v uv >/dev/null || { echo "ERROR: install uv first: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2; exit 1; }

echo "==> CARLA 0.9.15 at $CARLA_ROOT"
bash "$REPO_ROOT/scripts/setup_carla.sh"
echo "==> Bench2Drive (pinned, patched) and its 220 routes"
bash "$REPO_ROOT/scripts/setup_bench2drive.sh"
echo "==> daemon environment (.venv, Python 3.10 for CARLA's wheel)"
# shellcheck disable=SC1091
source "$REPO_ROOT/scripts/env.sh"
uv pip install --python "$REPO_ROOT/.venv/bin/python" -e "$REPO_ROOT" >/dev/null

for arg in "$@"; do
    case "$arg" in
        --perception) bash "$REPO_ROOT/scripts/setup_perception.sh" ;;
        --bev) bash "$REPO_ROOT/scripts/setup_perception.sh"; bash "$REPO_ROOT/scripts/setup_bev.sh" ;;
        --fail2drive) bash "$REPO_ROOT/scripts/setup_fail2drive.sh" ;;
        --tail2drive) bash "$REPO_ROOT/scripts/setup_tail2drive.sh" ;;
        --leaderboard2) bash "$REPO_ROOT/scripts/setup_leaderboard2.sh" ;;
        *) echo "unknown option $arg" >&2; exit 1 ;;
    esac
done
echo "==> done (CARLA_ROOT=$CARLA_ROOT: export it in the shells that run reins). Next: $REPO_ROOT/.venv/bin/reins doctor"
