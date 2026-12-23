# The simulator on an HPC cluster, the agent elsewhere

A full benchmark is 220 Bench2Drive routes or 200 Fail2Drive routes. An HPC cluster has the GPUs to run many
CARLAs at once, but you may not be allowed to run an agent CLI there, and many clusters refuse ssh port forwarding.
Reins can run CARLA, or AlpaSim ([ALPASIM.md](ALPASIM.md)), in a SLURM job on the cluster, while the agent, the code it writes and the perception services
stay on your machine. Every driving command then travels as one ordinary ssh command.

| Where | What |
|---|---|
| A SLURM job on the cluster | CARLA and the leaderboard, or AlpaSim, and the probe daemon, in *lanes* that each run one route after another |
| Your machine | `reins run` or `reins batch`, the agent CLI, its scripts, the perception services |

The simulation is paused while the agent thinks, so the distance costs wall-clock time, not score. It was tested
on Jean Zay (IDRIS): CARLA on its V100s, the agent on a GPU machine outside the cluster.

## How a command travels

    agent -> MCP server -> hpc_relay.py (your machine) -> ssh <login node> hpc_mailbox.py call -> files -> lane (job) -> daemon

- `reins/hpc_relay.py` takes the place of `scripts/run_session.sh`. It answers on `127.0.0.1:<probe port>` as the
  daemon would, so the MCP server, the agent and its prompt do not change.
- `reins/hpc_mailbox.py` writes each request to a file the job reads on the cluster's shared file system, waits for
  the reply, and returns it with the camera frames it names. The relay puts them in the local session directory
  and rewrites the paths in the reply.
- Every request has a number and reaches the daemon once. After a dropped connection the relay asks for the same
  number again, so the car never advances twice.
- A session with no command for 15 min is shut down, and a lane with no work for 15 min stops, so that GPUs are
  not held.
- The configuration's session switches (`ACCESS`, `PID_PRESET`, `CODE_FULL_RES`, `TFV6_CAMERAS`, `PRIV_EXTRAS`,
  ...) go with the request: the same inputs reach the same code as in a local run. The cluster checks them against
  `hpc_mailbox.PASSED_ON` and refuses anything else.
- When the route ends, the session's files come back, except the frames already sent and files over 50 MB (a long
  route's CARLA recording), which stay in `<POOL>/sessions/`.

## Set up once

**On the cluster**, a checkout of this repository with its `.venv` (`source scripts/env.sh` on a login node) and
`scripts/setup_bench2drive.sh` run. First unpack the two CARLA builds:

```bash
bash scripts/setup_carla_hpc.sh <ARCHIVE> <INSTALL>
```

> **Fail2Drive speed-limit maps on a cluster:** run `setup_carla_hpc.sh` *before* `scripts/setup_fail2drive.sh`, and
> pass `F2D_CARLA_ROOT=<INSTALL>/f2d_carla bash scripts/setup_fail2drive.sh`. Without `F2D_CARLA_ROOT` pointing at an
> already-unpacked Fail2Drive CARLA install, `setup_fail2drive.sh` will download and extract ~45 GB into `~/f2d_carla`
> (typically exceeding HPC `$HOME` quotas).

It keeps the downloads (CARLA 0.9.15, its additional maps, the Fail2Drive build, libjpeg) as archives in ARCHIVE
and unpacks them into INSTALL. Put ARCHIVE on a disk that lasts and INSTALL on the fast one. Fast disks are often
purged: Jean Zay's SCRATCH deletes files unread for 30 days, one file at a time. A pool job checks that the
installs still have every file and stops at once if not: run the setup again, in a CPU job (unpacking takes about
30 min). If the cluster's proxy blocks GitHub or www.ijg.org, copy Bench2Drive and `jpegsrc.v8.tar.gz` there from
another machine.

Then a site file for the job:

```bash
module load python/3.10.4                      # whatever gives python (or python3 / HPC_PYTHON) >= 3.8 and what env.sh needs
CARLA_ROOT=<INSTALL>/carla
F2D_CARLA_ROOT=<INSTALL>/f2d_carla
LD_LIBRARY_PATH=<INSTALL>/local/lib:$LD_LIBRARY_PATH
CARLA_INSTALLS="$CARLA_ROOT $F2D_CARLA_ROOT"   # checked when the job starts
```

**On your machine**, the usual install, the perception services if the configuration needs them, and an ssh alias
for a login node that works with `BatchMode=yes` (keys, no password prompt). CARLA is not needed here.

## Run

```bash
# on the cluster, from the repository: one V100, 2 CARLAs on it
sbatch -A <account> --time=02:00:00 --export=ALL,HPC_SITE=<site file> scripts/hpc_pool.sbatch <POOL> 2

# on your machine, once the job runs
export HPC_HOST=<ssh alias> HPC_CODE=<the repository on the cluster> HPC_POOL=<POOL>
.venv/bin/reins run 2091 --agent claude --config bev --hpc-lane 0
.venv/bin/reins batch routes.txt --hpc-lanes 2 --out sessions/b2d --agent claude --config bev --stop-pool
```

`reins batch --hpc-lanes N` drives N routes at once, one on each lane, each with its own probe port (pass
`--first-port` when running two parallel batches against different pools on the same machine). Run the same
command again to drive only the routes without a scored result: a route the leaderboard scored counts as done,
whatever its score, and a failed attempt is moved to `<out>/failed/` first (do not run two `reins batch` processes
against the same `--out` directory). `--stop-pool` ends the job when the batch is done (it is skipped automatically
if the batch uses only a subset of the pool's lanes or had no routes left to drive). Use absolute paths (not
`~`) for `HPC_CODE` and `HPC_POOL`. A route is named by its id or name, as the cluster's checkout resolves it, not
by a file.

The pool script's second argument is the number of CARLAs on each GPU (1 to 25, default 2). The `#SBATCH` lines are
Jean Zay's V100s; override them on the command line elsewhere. Each lane renders on its GPU through CARLA's
`-graphicsadapter` (Vulkan ignores `CUDA_VISIBLE_DEVICES`) and gets ports of its own.

A batch longer than one job: submit several jobs on the same POOL, one after the other
(`--dependency=afterany:<job>`). A lane takes no new route in the job's last 45 min (`RELAY_MIN_LEFT_S`, which
also sets the shortest job the script accepts); what is waiting goes to the next job. Give `reins run` a
`--load-timeout` longer than the wait between two jobs (default 3600 s with `--hpc-pool`), and do not reuse a POOL
that has a `stop` file.

`<session>/relay.jsonl` has the time each command took and how much of it was the daemon. `<session>/relay.log` is
the relay's own log; `launcher.log` is the session's, from the cluster. `<POOL>/gpu_<job>.csv` has the GPUs' load.

## What it takes

Measured on Jean Zay, one V100 (32 GB) with 2 lanes, the agent on a GPU machine outside the cluster, before the
port to Reins (with the same relay and the same session script):

- **Route follower, no LLM:** Bench2Drive routes 1711 (Town12) and 3364 (Town13) both completed, with no ssh
  retries. CARLA started in 15 s, the route loaded in about 170 s. A command took 0.7 to 0.9 s from the agent's
  side, 0.25 s of it in the daemon. The two CARLAs used 14 GB of the V100 and kept it 21% busy.
- **Claude Opus 5.5 with code and perception tools** (Depth Pro 2, SAM 3, TransFuser): Bench2Drive 1711 scored
  DS 100 (100 in a local run) and Fail2Drive Base_Animals_0075 DS 44.5 with one pedestrian hit (47.0 locally,
  the same hit). Both routes loaded in 6 to 8 min from the request. A command took 5 to 7 s (median), most of it
  the simulator advancing. The V100 had 17 of 32 GB used and was 13% busy; the job took 0.27 V100-hours.

Not tried yet: a batch over several chained jobs, and more than 2 CARLAs on one V100.

## AlpaSim

A lane runs whichever benchmark the agent asks for (`reins run --benchmark alpasim --hpc-pool ...`), with
`scripts/run_session_alpasim.sh` as in a local run. The site file sets `ALPASIM_GARAGE` (and, if AlpaSim lives
outside Alpasim_garage, `ALPASIM_ENV_SH` / `ALPASIM_SITE_ENV` and `PROJECT`). Each lane gets its own AlpaSim port
range from `alpasim_garage.ports`, and `Alpasim_garage`'s `Stack` builds a per-session `alpasim/scene_root` with
the ego hood overlays and per-stack `/tmp` bind. AlpaSim's rollout images (~350 MB a scene) and `scene_root` are
deleted when the scene ends unless `RELAY_KEEP_ROLLOUTS=1`.

```bash
sbatch -A <account> -p gpu_p6 -C h100 --gres=gpu:4 --cpus-per-task=96 --time=01:00:00 \
    --export=ALL,HPC_SITE=<site file>,RELAY_MIN_LEFT_S=1500 scripts/hpc_pool.sbatch <POOL> 3
.venv/bin/reins batch scenes.txt --hpc-lanes 12 --out sessions/alpasim --benchmark alpasim --agent claude --config bev
```

Measured on Jean Zay's H100s before the port to Reins / Alpasim_garage, with the agent outside the cluster:

- The commands of a local drive, replayed on Jean Zay, gave the same trajectory on all 362 ticks and the same
  score.
- 12 scenes at once on 4 H100s (3 lanes per GPU), Claude Opus 5.5 in the `bev` configuration: all completed,
  with no ssh retries. Mean score 0.75, $1.47 a drive, 1.07 GPU-hours. A simulator step took 0.99 s (0.54 s with
  one lane on a GPU), and the relay added 1.4 s to a command (median). The GPUs were 35% busy, 24 of 80 GB used.
  More than 3 lanes per GPU has not been tried; each lane also needs CPU cores.
