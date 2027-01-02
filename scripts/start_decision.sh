#!/usr/bin/env bash
# Start the isolated System-1.5 decision watchdog service on 127.0.0.1:8786.
#
# Reads REINS_DECISION_API_KEY from $REINS_SECRETS_FILE (default ~/.config/reins/secrets.env,
# chmod 600, outside the git repository) so keys are never committed or passed on CLI args.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SECRETS_FILE="${REINS_SECRETS_FILE:-$HOME/.config/reins/secrets.env}"
VENV_PY="${REINS_DECISION_PYTHON:-$REPO_ROOT/.venv-decision/bin/python}"
BACKEND="${REINS_DECISION_BACKEND:-gemini_decision}"
MODEL="${REINS_DECISION_MODEL:-gemini-decision-2}"
PORT="${REINS_DECISION_PORT:-8786}"

if [ -f "$SECRETS_FILE" ]; then
    perm="$(stat -c '%a' "$SECRETS_FILE" 2>/dev/null || echo 600)"
    if [ "$perm" != "600" ] && [ "$perm" != "400" ]; then
        echo "WARNING: $SECRETS_FILE has permissions $perm (recommended: chmod 600 $SECRETS_FILE)" >&2
    fi
    set -a
    # shellcheck disable=SC1090
    source "$SECRETS_FILE"
    set +a
fi

exec "$VENV_PY" -u "$REPO_ROOT/reins/decision_server.py" \
    --backend "$BACKEND" --model "$MODEL" --host 127.0.0.1 --port "$PORT"
