#!/usr/bin/env bash
# Fetch the official CARLA Leaderboard 2.0 + ScenarioRunner and the Longest6 v2 (36 routes) and
# Town13 Val (20 routes) splits via the pinned LEAD tree (third_party/lead). Idempotent.
#
#   bash scripts/setup_leaderboard2.sh
#
# Reuses third_party/lead if scripts/setup_bev.sh already cloned it; does not create .venv-bev or
# download TransFuser checkpoints, so configs cam and gt can run Longest6 v2 / Town13 Val too.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP="$REPO_ROOT/third_party"
: "${LEAD_COMMIT:=730bc1a2f44d5f28312dd55f0ca958e94a24c038}"

if [ ! -d "$TP/lead/.git" ]; then
    git clone --branch cvpr2026 https://github.com/kesai-labs/lead.git "$TP/lead"
fi
git -C "$TP/lead" checkout -q "$LEAD_COMMIT"

n_l6=$(find "$TP/lead/data/benchmark_routes/longest6" -maxdepth 1 -name '*.xml' 2>/dev/null | wc -l)
n_t13=$(find "$TP/lead/data/benchmark_routes/Town13" -maxdepth 1 -name '*.xml' 2>/dev/null | wc -l)
[ -d "$TP/lead/3rd_party/leaderboard/leaderboard" ] || { echo "ERROR: Leaderboard 2.0 missing in $TP/lead/3rd_party" >&2; exit 1; }
echo "CARLA Leaderboard 2.0 ready: Longest6 v2 ($n_l6 routes), Town13 Val ($n_t13 routes)"
