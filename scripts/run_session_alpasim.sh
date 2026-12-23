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
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCENE="${1:?usage: run_session_alpasim.sh <clipgt-SCENE_ID> <SESSION_DIR>}"
SESSION_DIR="$(realpath -m "${2:?session dir}")"
: "${ALPASIM_GARAGE:?set ALPASIM_GARAGE to an Alpasim_garage checkout (docs/ALPASIM.md)}"
[ "${ACCESS:-sensors}" = sensors ] || { echo "ERROR: AlpaSim sessions are on the sensors track only" >&2; exit 1; }
[ ! -e "$SESSION_DIR/result.json" ] || { echo "ERROR: $SESSION_DIR already has a result.json" >&2; exit 1; }
mkdir -p "$SESSION_DIR"
sed -E "s/^access:.*/access: sensors/" "$REPO_ROOT/reins/config.yaml" > "$SESSION_DIR/config.yaml"
if [ "${CODE_FULL_RES:-1}" = 1 ]; then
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
if [ -n "${ALPASIM_ENV_SH:-}" ] && [ -z "${ALPASIM_SITE_ENV:-}" ]; then
    export ALPASIM_SITE_ENV="$ALPASIM_ENV_SH"
fi
# shellcheck disable=SC1091
source "$ALPASIM_GARAGE/env.sh"
set -u
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
cd "$SESSION_DIR"
exec python -m reins.alpasim_session "$SCENE" "$SESSION_DIR"
