#!/bin/bash -l
# The two CARLA builds on an HPC cluster (docs/HPC.md), where the fast disk is purged
# and the lasting one is short of files (Jean Zay: SCRATCH deletes files unread for 30 days, WORK has a quota of
# files per group). The downloads are kept as three archives in ARCHIVE, the lasting disk, and unpacked into
# INSTALL, the fast one, whenever a file of the install is missing: run it again when a job says so.
#
#   bash scripts/setup_carla_hpc.sh ARCHIVE INSTALL
#   bash scripts/setup_carla_hpc.sh --check DIR...     exit 1 if one of these installs lost a file (hpc_pool.sbatch)
#
# Makes INSTALL/carla (CARLA 0.9.15 with the additional maps: Bench2Drive), INSTALL/f2d_carla (Fail2Drive's
# build) and INSTALL/local/lib/libjpeg.so.8 (CARLA needs it, Jean Zay does not have it). The first run downloads
# about 50 GB: on Jean Zay, run it on a login node or in a prepost job, which reach the internet.
# Unpacking takes about 30 min: a CPU job (prepost), not a GPU one. Jean Zay's proxy refuses www.ijg.org (and
# GitHub, for scripts/setup_bench2drive.sh and the Fail2Drive speed limits): put jpegsrc.v8.tar.gz in ARCHIVE from
# another machine.
set -euo pipefail

# The files an install was unpacked with: those CARLA and Python write later (logs, bytecode) are left out
count() {
    local d="${1%/}"
    find "$d" -type f ! -name .unpacked ! -path '*/__pycache__/*' ! -path "$d/CarlaUE4/Saved/*" | wc -l
}

# An install is complete when it has at least as many files as when it was unpacked: the purge deletes
# single files (a map never driven goes first), while a stray extra file should not trigger a 50 GB re-unpack.
complete() {
    local d="${1%/}"
    [ -f "$d/.unpacked" ] && [ -f "$d/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping" ] \
        && [ "$(count "$d")" -ge "$(cat "$d/.unpacked")" ]
}

if [ "${1:-}" = --check ]; then
    shift
    for d in "$@"; do
        complete "$d" || { echo "ERROR: $d is not complete (purged?): run scripts/setup_carla_hpc.sh again, in a CPU job" >&2; exit 1; }
    done
    exit 0
fi

ARCHIVE="${1:?usage: setup_carla_hpc.sh ARCHIVE INSTALL}"
INSTALL="${2:?usage: setup_carla_hpc.sh ARCHIVE INSTALL}"
CARLA_BASE="${CARLA_DOWNLOAD_BASE:-https://carla-releases.s3.us-east-005.backblazeb2.com/Linux}"
F2D_URL="${F2D_CARLA_URL:-https://huggingface.co/datasets/SimonGer/fail2drive/resolve/main/fail2drive_simulator.tar.gz}"
JPEG_URL="https://www.ijg.org/files/jpegsrc.v8.tar.gz"
mkdir -p "$ARCHIVE" "$INSTALL"

fetch() {   # URL NAME: into ARCHIVE once
    [ -s "$ARCHIVE/$2" ] && return 0
    echo "downloading $2"
    wget --continue --progress=dot:giga -O "$ARCHIVE/$2.part" "$1"
    mv "$ARCHIVE/$2.part" "$ARCHIVE/$2"
}

unpack() {   # DIR ARCHIVE...
    local dir="$1"; shift
    if complete "$dir"; then echo "$dir: complete"; return 0; fi
    echo "$dir: unpacking $*"
    rm -rf "${dir:?}"
    mkdir -p "$dir"
    for a in "$@"; do tar -xzf "$ARCHIVE/$a" -C "$dir"; done
    chmod +x "$dir/CarlaUE4.sh"
    count "$dir" > "$dir/.unpacked"
    echo "$dir: $(cat "$dir/.unpacked") files"
}

fetch "$CARLA_BASE/CARLA_0.9.15.tar.gz" CARLA_0.9.15.tar.gz
fetch "$CARLA_BASE/AdditionalMaps_0.9.15.tar.gz" AdditionalMaps_0.9.15.tar.gz
fetch "$F2D_URL" fail2drive_simulator.tar.gz
fetch "$JPEG_URL" jpegsrc.v8.tar.gz
[ "${FETCH_ONLY:-0}" = 1 ] && exit 0

unpack "$INSTALL/carla" CARLA_0.9.15.tar.gz AdditionalMaps_0.9.15.tar.gz
unpack "$INSTALL/f2d_carla" fail2drive_simulator.tar.gz

if [ ! -f "$INSTALL/local/lib/libjpeg.so.8" ]; then
    build="$(mktemp -d "${TMPDIR:-$INSTALL}/jpeg.XXXXXX")"
    trap 'rm -rf "$build"' EXIT
    tar -xzf "$ARCHIVE/jpegsrc.v8.tar.gz" -C "$build"
    (cd "$build/jpeg-8" && ./configure --prefix="$INSTALL/local" > /dev/null && make -s && make -s install)
    rm -rf "$build"
    trap - EXIT
fi
echo "CARLA_ROOT=$INSTALL/carla F2D_CARLA_ROOT=$INSTALL/f2d_carla LD_LIBRARY_PATH=$INSTALL/local/lib"
