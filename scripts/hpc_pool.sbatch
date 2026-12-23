#!/bin/bash -l
# CARLA sessions on an HPC cluster for agents that run elsewhere (docs/HPC.md): LANES_PER_GPU lanes on each GPU
# of the job, each running the sessions the agents' machine hands it, until POOL/stop exists or no work has come
# for 15 min. Only CARLA, the leaderboard and the probe daemon run here: no agent, no perception model.
#
#   sbatch -A <account> --gres=gpu:1 --cpus-per-task=10 --time=02:00:00 \
#       --export=ALL,HPC_SITE=<site file> scripts/hpc_pool.sbatch POOL [LANES_PER_GPU]
#
# Submit from this repository on the cluster. LANES_PER_GPU (2): CARLAs at once on each GPU, 1 to 25.
# The #SBATCH lines below are Jean Zay's V100s; override them on the command line elsewhere.
# Env: HPC_SITE: a file setting CARLA_ROOT, F2D_CARLA_ROOT, LD_LIBRARY_PATH (CARLA needs libjpeg.so.8), loading
#      the cluster's python module if needed, and CARLA_INSTALLS: the installs of scripts/setup_carla_hpc.sh to
#      check before starting. RELAY_MIN_LEFT_S (2700): a lane takes no new route in the job's last seconds.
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
# A purged fast disk deletes single files: a CARLA missing one map fails only on the route that needs it
# shellcheck disable=SC2086
[ -z "${CARLA_INSTALLS:-}" ] || bash "$CODE/scripts/setup_carla_hpc.sh" --check $CARLA_INSTALLS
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
(while true; do nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits; sleep 10; done) > "$POOL/gpu_$SLURM_JOB_ID.csv" &
WATCH=$!
trap 'kill "$WATCH" 2>/dev/null || true' EXIT
cd "$CODE"
pids=()
# Lane k is on GPU k modulo the number of GPUs: the first lanes of a small batch are on different GPUs.
for ((j = 0; j < PER_GPU; j++)); do
    for g in "${!GPUS[@]}"; do
        k=$((j * ${#GPUS[@]} + g))
        # LANE_GPU_INDEX: CARLA renders with Vulkan, which ignores CUDA_VISIBLE_DEVICES: hpc_mailbox passes it as
        # CARLA's -graphicsadapter
        env CUDA_VISIBLE_DEVICES="${GPUS[g]}" LANE_GPU_INDEX="$g" "$PY" -u reins/hpc_mailbox.py lane "$POOL" "$k" &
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
