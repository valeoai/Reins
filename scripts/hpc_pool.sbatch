#!/bin/bash -l
# CARLA and AlpaSim sessions on an HPC cluster for agents that run elsewhere (docs/HPC.md): LANES_PER_GPU lanes on
# each GPU of the job, each running the sessions the agents' machine hands it, until POOL/stop exists or no work
# has come for 15 min. Only the simulator and the probe daemon run here: no agent, no perception model.
#
#   sbatch -A <account> --gres=gpu:1 --cpus-per-task=10 --time=02:00:00 \
#       --export=ALL,HPC_SITE=<site file> scripts/hpc_pool.sbatch POOL [LANES_PER_GPU]
#
# Submit from this repository on the cluster. LANES_PER_GPU (2): simulators at once on each GPU, 1 to 25.
# The #SBATCH lines below are Jean Zay's V100s; override them on the command line elsewhere.
# Env: HPC_SITE: a file setting CARLA_ROOT, F2D_CARLA_ROOT, LD_LIBRARY_PATH (CARLA needs libjpeg.so.8), loading
#      the cluster's python module if needed, and CARLA_INSTALLS: the installs of scripts/setup_carla_hpc.sh to
#      check before starting. For AlpaSim: ALPASIM_GARAGE (and optionally ALPASIM_ENV_SH / ALPASIM_SITE_ENV and
#      PROJECT for Alpasim_garage/env.sh). RELAY_MIN_LEFT_S (2700): no new route in the job's last seconds.
#      RELAY_KEEP_ROLLOUTS (0): 1 keeps AlpaSim's rollout images and staged scene_root.
#      A site may set both: a lane then runs whichever benchmark the agent asks for. AlpaSim runs on H100s on
#      Jean Zay: -p gpu_p6 -C h100 --cpus-per-task=24 per GPU, 3 lanes each.
#SBATCH --job-name=reins_pool
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
set -euo pipefail
POOL="${1:?usage: hpc_pool.sbatch POOL [LANES_PER_GPU]}"
PER_GPU="${2:-2}"
[[ "$PER_GPU" =~ ^[0-9]+$ ]] && [ "$PER_GPU" -ge 1 ] && [ "$PER_GPU" -le 25 ] \
    || { echo "ERROR: LANES_PER_GPU must be 1 to 25, not '$PER_GPU'" >&2; exit 1; }
CODE="${SLURM_SUBMIT_DIR:?submit from the repository}"
# set +u: a site may load modules, whose scripts read unset variables
set -a +u
# shellcheck disable=SC1090
source "${HPC_SITE:?}"
set +a -u
if [ -n "${ALPASIM_GARAGE:-}" ]; then
    set +u
    if [ -n "${ALPASIM_ENV_SH:-}" ] && [ -z "${ALPASIM_SITE_ENV:-}" ]; then
        export ALPASIM_SITE_ENV="$ALPASIM_ENV_SH"
    fi
    # shellcheck disable=SC1091
    source "$ALPASIM_GARAGE/env.sh"
    set -u
fi
# A purged fast disk deletes single files: a CARLA missing one map fails only on the route that needs it
if [ -n "${CARLA_INSTALLS:-}" ]; then
    read -r -a _carla_dirs <<< "$CARLA_INSTALLS"
    bash "$CODE/scripts/setup_carla_hpc.sh" --check "${_carla_dirs[@]}"
fi
# A lane takes no new route in the job's last RELAY_MIN_LEFT_S (hpc_mailbox.py): a shorter job would do nothing
MIN_LEFT="${RELAY_MIN_LEFT_S:-2700}"
if [ -n "${SLURM_JOB_END_TIME:-}" ] && [ $((SLURM_JOB_END_TIME - $(date +%s))) -le "$MIN_LEFT" ]; then
    echo "ERROR: the job ends before RELAY_MIN_LEFT_S=$MIN_LEFT s: no lane would take a route" >&2; exit 1
fi
mkdir -p "$POOL/lanes" "$POOL/sessions"
IFS=, read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:?}"
echo "host $(hostname)  code $(git -C "$CODE" rev-parse --short HEAD 2>/dev/null || cat "$CODE/GIT_HEAD_SHA" 2>/dev/null || echo unknown)  CARLA ${CARLA_INSTALLS:-unchecked}  GPUs ${GPUS[*]}, $PER_GPU lanes each"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
PY="${HPC_PYTHON:-python}"
command -v "$PY" >/dev/null 2>&1 || PY=python3
ALPASIM_PY="$PY"
if [ -n "${ALPASIM_GARAGE:-}" ]; then
    if [ -n "${ALPASIM_PYTHON:-}" ] && [ -x "$ALPASIM_PYTHON" ]; then
        ALPASIM_PY="$ALPASIM_PYTHON"
    elif [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
        ALPASIM_PY="$VIRTUAL_ENV/bin/python"
    elif [ -x "$ALPASIM_GARAGE/.venv/bin/python" ]; then
        ALPASIM_PY="$ALPASIM_GARAGE/.venv/bin/python"
    fi
fi
(sp=""; trap 'kill "${sp:-}" 2>/dev/null || true; exit 0' TERM; while true; do nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits; sleep 10 & sp=$!; wait "$sp" 2>/dev/null || true; done) > "$POOL/gpu_$SLURM_JOB_ID.csv" 2>/dev/null &
WATCH=$!
pids=()
ff_pids=()
cleanup() {
    kill "${WATCH:-}" 2>/dev/null || true
    for p in ${pids[@]+"${pids[@]}"}; do
        kill "$p" 2>/dev/null || true
    done
    for p in ${ff_pids[@]+"${ff_pids[@]}"}; do
        kill "$p" 2>/dev/null || true
    done
}
trap cleanup EXIT INT TERM
cd "$CODE"
# Optional local FlexFuser-D1 System-1 /plan server per GPU (for --guarded-cruise on AlpaSim HPC pools).
FF_BASE_PORT="${FLEXFUSER_BASE_PORT:-8785}"
if [ -n "${ALPASIM_GARAGE:-}" ] && [ -n "${FLEXFUSER_CKPT:-}" ] && [ -n "${FLEXFUSER_PY:-}" ]; then
    for g in "${!GPUS[@]}"; do
        ff_port=$((FF_BASE_PORT + g))
        CUDA_VISIBLE_DEVICES="${GPUS[g]}" "$FLEXFUSER_PY" -u "$CODE/reins/flexfuser_server.py" \
            --checkpoint "$FLEXFUSER_CKPT" --host 127.0.0.1 --port "$ff_port" --device cuda:0 \
            > "$POOL/flexfuser_gpu${g}.log" 2>&1 &
        ff_pids+=($!)
    done
    for g in "${!GPUS[@]}"; do
        ff_port=$((FF_BASE_PORT + g))
        ok=0
        for _ in $(seq 90); do
            if "$PY" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${ff_port}/health', timeout=2).read()" >/dev/null 2>&1; then
                ok=1
                break
            fi
            sleep 2
        done
        if [ "$ok" != 1 ]; then
            echo "ERROR: local flexfuser_server on GPU $g (:$ff_port) failed to start" >&2
            tail -n 30 "$POOL/flexfuser_gpu${g}.log" >&2 || true
            exit 1
        fi
        echo "FLEXFUSER_UP gpu=${GPUS[g]} port=$ff_port"
    done
fi
# Lane k is on GPU k modulo the number of GPUs: the first lanes of a small batch are on different GPUs.
for ((j = 0; j < PER_GPU; j++)); do
    for g in "${!GPUS[@]}"; do
        k=$((j * ${#GPUS[@]} + g))
        # LANE_GPU_INDEX: CARLA renders with Vulkan, which ignores CUDA_VISIBLE_DEVICES: hpc_mailbox passes it as
        # CARLA's -graphicsadapter
        lane_env=(CUDA_VISIBLE_DEVICES="${GPUS[g]}" GPU_RANK=0 LANE_GPU_INDEX="$g")
        if [ -n "${ALPASIM_GARAGE:-}" ]; then
            # AlpaSim's run_alpasim_local.py overrides CUDA_VISIBLE_DEVICES with services.*.gpus=[GPU_RANK],
            # so pass the job-local GPU index (GPUS[g]) rather than 0, and keep all job GPUs visible.
            lane_env=(GPU_RANK="${GPUS[g]}" LANE_GPU_INDEX="$g")
            # AlpaSim's services on this GPU, on ports of this lane's own (Alpasim_garage keeps 25 ranges per GPU)
            node_gpu="$(LOCAL_RANK=$g "$ALPASIM_PY" -m alpasim_garage.ports)"
            ports="$(ALPASIM_GARAGE_NODE_GPU="$node_gpu" "$ALPASIM_PY" -m alpasim_garage.ports "$j" "$node_gpu")"
            lane_env+=(ALPASIM_GARAGE_NODE_GPU="$node_gpu" ALPASIM_GARAGE_PORTS="$ports")
            if [ -n "${FLEXFUSER_CKPT:-}" ] && [ -n "${FLEXFUSER_PY:-}" ]; then
                lane_env+=(TFV6_CRUISE_ADDR="127.0.0.1:$((FF_BASE_PORT + g))")
            fi
        fi
        env "${lane_env[@]}" "$PY" -u reins/hpc_mailbox.py lane "$POOL" "$k" &
        pids+=($!)
    done
done
echo "{\"lanes\": ${#pids[@]}, \"gpus\": ${#GPUS[@]}, \"lanes_per_gpu\": $PER_GPU, \"job\": \"$SLURM_JOB_ID\"}" > "$POOL/.pool.json"
mv "$POOL/.pool.json" "$POOL/pool.json"
echo "POOL_UP ${#pids[@]} lanes"
failed=0
for p in "${pids[@]}"; do
    wait "$p" || { echo "a lane failed"; failed=1; }
done
echo "POOL_DONE"
exit "$failed"
