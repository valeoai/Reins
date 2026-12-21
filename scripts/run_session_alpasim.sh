#!/usr/bin/env bash
# Launch one probe session on an AlpaSim PAI scene: the counterpart of run_session.sh, called by
# reins run --benchmark alpasim. Blocks until the scene ends (reins/alpasim_session.py).
#
#   bash scripts/run_session_alpasim.sh <clipgt-SCENE_ID> <SESSION_DIR>
#
# Needs a Drive_gym checkout with its AlpaSim install, and NRE's requirements (docs/ALPASIM.md).
# Env: DRIVE_GYM (required)  PROBE_PORT (8790)  GPU_RANK (0)  CODE_FULL_RES (0)
#      ALPASIM_ENV_SH ($DRIVE_GYM/alpasim_env.sh): Drive_gym's environment (Jean Zay: jz/alpasim_env.sh)
#      ALPASIM_PROBE_PAI ($HOME/.cache/reins/alpasim_pai): this harness's own scene root and cache
#      FLEXFUSER (0): 1 = write FlexFuser's input with every percept (config bev)
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCENE="${1:?usage: run_session_alpasim.sh <clipgt-SCENE_ID> <SESSION_DIR>}"
SESSION_DIR="$(realpath -m "${2:?session dir}")"
: "${DRIVE_GYM:?set DRIVE_GYM to a Drive_gym checkout (docs/ALPASIM.md)}"
[ "${ACCESS:-sensors}" = sensors ] || { echo "ERROR: AlpaSim sessions are on the sensors track only" >&2; exit 1; }
[ ! -e "$SESSION_DIR/result.json" ] || { echo "ERROR: $SESSION_DIR already has a result.json" >&2; exit 1; }
mkdir -p "$SESSION_DIR"
sed -E "s/^access:.*/access: sensors/" "$REPO_ROOT/reins/config.yaml" > "$SESSION_DIR/config.yaml"
if [ "${CODE_FULL_RES:-0}" = 1 ]; then
    sed -i -E "s/^  full_res_frames:.*/  full_res_frames: true/" "$SESSION_DIR/config.yaml"
fi
# 20 s clip = 200 steps of 0.1 s, the first 1.7 s replayed: about 180 driven steps of 2 ticks
export PROBE_TICK_BUDGET="${PROBE_TICK_BUDGET:-360}" PROBE_PORT="${PROBE_PORT:-8790}" PROBE_HOST=127.0.0.1
cat > "$SESSION_DIR/session.json" <<EOF
{"benchmark": "alpasim", "route": "$SCENE", "access": "sensors", "probe_addr": "127.0.0.1:$PROBE_PORT",
 "max_ticks": $PROBE_TICK_BUDGET, "harmonizer": "1", "started": "$(date -Iseconds)",
 "repo_commit": "$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || cat "$REPO_ROOT/GIT_HEAD_SHA" 2>/dev/null || echo unknown)"}
EOF
set +u
# shellcheck disable=SC1091
source "${ALPASIM_ENV_SH:-$DRIVE_GYM/alpasim_env.sh}"
set -u
export PYTHONPATH="$REPO_ROOT:$PYTHONPATH"
# The hood overlays ship in AlpaSim's checkout, but a scene root's own ego-hoods folder may be empty, and
# NRE then renders no hood without a word. This harness gets its own scene root (the same scenes, plus
# the hoods) and cache, so other users of the shared folder keep the photos they had.
PAI="${ALPASIM_PROBE_PAI:-$HOME/.cache/reins/alpasim_pai}"
mkdir -p "$PAI/root/nre-artifacts" "$PAI/cache"
ln -sfn "$(realpath "$ALPASIM_PAI_ROOT/nre-artifacts/all-usdzs")" "$PAI/root/nre-artifacts/all-usdzs"
ln -sfn "$ALPASIM_ROOT/data/nre-artifacts/ego-hoods" "$PAI/root/nre-artifacts/ego-hoods"
export ALPASIM_PAI_ROOT="$PAI/root" ALPASIM_PAI_CACHE="$PAI/cache"
# Where NRE runs in a container (Jean Zay), Drive_gym binds the scene root: these links lead out of it. Without
# the second, NRE would again draw no hood and not say so.
BINDS="$(realpath "$PAI/root/nre-artifacts/all-usdzs"),$(realpath "$PAI/root/nre-artifacts/ego-hoods")"
export SINGULARITY_BIND="$BINDS" APPTAINER_BIND="$BINDS"
cd "$SESSION_DIR"
exec python -m reins.alpasim_session "$SCENE" "$SESSION_DIR"
