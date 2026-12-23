#!/usr/bin/env bash
# Install Tail2Drive (valeoai/tail2drive) and its standalone runtime alongside Reins.
#
#   bash scripts/setup_tail2drive.sh
#
# Tail2Drive requires CARLA 1.0 (NOT 0.9.15) with AdditionalMaps 1.0 and the content packs from
# the v1.0.1 GitHub release. This script:
#   1. Clones valeoai/tail2drive (pinned) to third_party/tail2drive and verifies its 75 routes.
#   2. Installs the pinned carla_garage evaluator runtime via tools/install_tail2drive_runtime.py.
#   3. Downloads, SHA-256 checks, and extracts the v1.0.1 content packs (unless already present).
#   4. Creates a dedicated Python 3.10 venv (.venv-tail2drive) with CARLA 1.0's dependencies and
#      shapely==1.8.5.post1 built from source (see Tail2Drive's Dockerfile for why).
#
# Env: TAIL2DRIVE_ROOT          checkout path (default $REPO_ROOT/third_party/tail2drive)
#      T2D_REPO_URL             git remote (default https://github.com/valeoai/tail2drive.git)
#      T2D_REF                  pinned commit (default 4a90bbe2a1dea152f79e975dc819b4108536384d)
#      T2D_CARLA_ROOT           CARLA 1.0 install with CarlaUnreal.sh (default $HOME/carla-1.0)
#      CORNER_RUNTIME           override the installed carla_garage Bench2Drive directory
#      CORNER_PACKS             where content packs live (default $TAIL2DRIVE_ROOT/content-packs)
#      T2D_PACKS_URL            override the carla-content-packs.tar.gz release URL
#      T2D_VENV                 venv path (default $REPO_ROOT/.venv-tail2drive)
#      T2D_SKIP_PACKS_DOWNLOAD=1  skip downloading content packs
#      T2D_SKIP_VENV=1            skip creating .venv-tail2drive (e.g. inside Tail2Drive's Docker image)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAIL2DRIVE_ROOT="${TAIL2DRIVE_ROOT:-$REPO_ROOT/third_party/tail2drive}"
T2D_REPO_URL="${T2D_REPO_URL:-https://github.com/valeoai/tail2drive.git}"
T2D_REF="${T2D_REF:-4a90bbe2a1dea152f79e975dc819b4108536384d}"
T2D_CARLA_ROOT="${T2D_CARLA_ROOT:-$HOME/carla-1.0}"
CORNER_RUNTIME="${CORNER_RUNTIME:-$TAIL2DRIVE_ROOT/.runtime/carla-garage/Bench2Drive}"
CORNER_PACKS="${CORNER_PACKS:-$TAIL2DRIVE_ROOT/content-packs}"
T2D_PACKS_URL="${T2D_PACKS_URL:-https://github.com/valeoai/tail2drive/releases/download/v1.0.1/carla-content-packs.tar.gz}"
T2D_VENV="${T2D_VENV:-$REPO_ROOT/.venv-tail2drive}"

echo "=== Tail2Drive setup ==="
echo "    checkout:     $TAIL2DRIVE_ROOT"
echo "    runtime:      $CORNER_RUNTIME"
echo "    packs:        $CORNER_PACKS"
echo "    CARLA 1.0:    $T2D_CARLA_ROOT"
echo "    venv:         $T2D_VENV"

# --- 1/4  valeoai/tail2drive checkout -----------------------------------------------------------
if [ -f "$TAIL2DRIVE_ROOT/release/tail2drive-75/manifest.json" ]; then
    echo "==> [1/4] Tail2Drive already present at $TAIL2DRIVE_ROOT. Skipping clone."
else
    mkdir -p "$(dirname "$TAIL2DRIVE_ROOT")"
    echo "==> [1/4] cloning $T2D_REPO_URL @ $T2D_REF"
    git clone --no-checkout "$T2D_REPO_URL" "$TAIL2DRIVE_ROOT"
    git -C "$TAIL2DRIVE_ROOT" checkout --detach "$T2D_REF"
fi
python3 "$TAIL2DRIVE_ROOT/tools/run_tail2drive.py" --verify-only

# --- 2/4  pinned carla_garage runtime -----------------------------------------------------------
if [ -f "$CORNER_RUNTIME/leaderboard/leaderboard/leaderboard_evaluator.py" ]; then
    echo "==> [2/4] Tail2Drive runtime already installed at $CORNER_RUNTIME. Skipping."
else
    RUNTIME_DEST="$(dirname "$CORNER_RUNTIME")"
    echo "==> [2/4] installing Tail2Drive runtime into $RUNTIME_DEST (requires git >= 2.35)"
    python3 "$TAIL2DRIVE_ROOT/tools/install_tail2drive_runtime.py" --destination "$RUNTIME_DEST"
fi

# --- 3/4  v1.0.1 content packs ------------------------------------------------------------------
count_packs() {
    find "$CORNER_PACKS" -maxdepth 2 -name carla-pack.json 2>/dev/null | wc -l
}
if [ "$(count_packs)" -gt 0 ]; then
    echo "==> [3/4] content packs already present ($(count_packs) packs in $CORNER_PACKS). Skipping."
elif [ "${T2D_SKIP_PACKS_DOWNLOAD:-0}" = "1" ]; then
    echo "==> [3/4] skipping content packs download (T2D_SKIP_PACKS_DOWNLOAD=1)."
else
    TARBALL="$TAIL2DRIVE_ROOT/carla-content-packs.tar.gz"
    echo "==> [3/4] downloading content packs from $T2D_PACKS_URL"
    wget --continue --progress=dot:giga -O "$TARBALL" "$T2D_PACKS_URL"
    (cd "$TAIL2DRIVE_ROOT" && sha256sum -c release/tail2drive-75/pack-archive.sha256)
    mkdir -p "$CORNER_PACKS"
    echo "==> extracting content packs into $CORNER_PACKS"
    tar -xzf "$TARBALL" -C "$CORNER_PACKS"
    echo "    extracted $(count_packs) packs. You can remove the tarball: rm $TARBALL"
fi

# --- 4/4  dedicated Python 3.10 venv (carla==1.0) -----------------------------------------------
if [ "${T2D_SKIP_VENV:-0}" = "1" ]; then
    echo "==> [4/4] skipping venv setup (T2D_SKIP_VENV=1)."
else
    if [ ! -x "$T2D_VENV/bin/python" ]; then
        echo "==> [4/4] creating Python 3.10 venv at $T2D_VENV"
        if command -v uv >/dev/null 2>&1; then
            uv venv --python 3.10 "$T2D_VENV"
        elif command -v python3.10 >/dev/null 2>&1; then
            python3.10 -m venv "$T2D_VENV"
        else
            echo "ERROR: need uv or python3.10 to create $T2D_VENV" >&2
            exit 1
        fi
    fi
    if command -v uv >/dev/null 2>&1; then
        PIP=(uv pip install --python "$T2D_VENV/bin/python")
    else
        PIP=("$T2D_VENV/bin/python" -m pip install)
    fi
    echo "==> installing Tail2Drive Python dependencies into $T2D_VENV"
    "${PIP[@]}" 'setuptools<81' -r "$TAIL2DRIVE_ROOT/release/tail2drive-75/requirements.txt" pytest
    # Build shapely 1.8.5.post1 from source against system GEOS (see Tail2Drive Dockerfile:
    # the manylinux wheel bundles its own GEOS which can break torch CUDA init).
    "${PIP[@]}" 'cython<3'
    "${PIP[@]}" --no-binary shapely --no-build-isolation --no-deps 'shapely==1.8.5.post1'
    WHEEL="$(ls "$T2D_CARLA_ROOT"/PythonAPI/carla/dist/carla-*cp310*.whl 2>/dev/null | head -n 1 || true)"
    if [ -n "$WHEEL" ]; then
        "${PIP[@]}" --no-deps "$WHEEL"
    else
        echo "WARNING: no local CARLA 1.0 wheel under $T2D_CARLA_ROOT/PythonAPI/carla/dist/; skipping carla wheel."
        echo "         Install carla==1.0 once CARLA 1.0 is present (or re-run with T2D_CARLA_ROOT=...)."
    fi
fi

if [ ! -x "$T2D_CARLA_ROOT/CarlaUnreal.sh" ]; then
    echo ""
    echo "WARNING: no CARLA 1.0 server found at T2D_CARLA_ROOT=$T2D_CARLA_ROOT."
    echo "         Tail2Drive requires CARLA 1.0 with AdditionalMaps 1.0 (NOT CARLA 0.9.15)."
    echo "         See $TAIL2DRIVE_ROOT/release/tail2drive-75/README.md (Docker is the supported path)."
fi

echo "=== COMPLETE: Tail2Drive checkout at $TAIL2DRIVE_ROOT"
echo "    next:  T2D_CARLA_ROOT=$T2D_CARLA_ROOT .venv/bin/reins run busstop-0006 --benchmark tail2drive --agent none --config cam"
echo "    Tail2Drive is Apache-2.0. Its routes and scenarios are a HELD-OUT benchmark:"
echo "    never train or tune on them (benchmark/TAIL2DRIVE.md)."
