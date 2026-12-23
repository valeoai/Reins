# Driving AlpaSim scenes

`reins run --benchmark alpasim` drives a scene of NVIDIA's AlpaSim (the Physical AI track): a real 20 s drive,
reconstructed (NuRec) and rendered by NRE. The agent, the MCP tools, the daemon, the code tool and the
perception services are the ones of a CARLA run on the sensors track. `reins/alpasim_session.py` hosts the
daemon (`reins/agent.py`, unmodified) on stub CARLA modules. It feeds the daemon the simulator's cameras and
egomotion, and hands the agent's plans to AlpaSim's controller.

AlpaSim scores are their own benchmark: never pool them with Bench2Drive or Fail2Drive.

## What it needs

- A GPU with compute capability 8.0 or more (NRE), and AlpaSim's own requirements.
- An [Alpasim_garage](https://github.com/valeoai/Alpasim_garage) checkout with its AlpaSim install and scenes
  (`alpasim_garage` step-wise env). `scripts/run_session_alpasim.sh` sources its `env.sh`. If your AlpaSim
  install lives outside Alpasim_garage, set `ALPASIM_ENV_SH` (or `ALPASIM_SITE_ENV`) and `PROJECT` as documented
  in `Alpasim_garage/env.sh`.
- The perception services (`bash scripts/setup.sh --perception`, then `scripts/run_perception_server.sh`) for the `depseg`
  and `bev` configurations.
- For `bev`: FlexFuser in place of TransFuser (below).

```bash
export ALPASIM_GARAGE=<Alpasim_garage checkout>
.venv/bin/reins run clipgt-<uuid> --benchmark alpasim --agent none --config cam      # install check, no LLM
.venv/bin/reins run clipgt-<uuid> --benchmark alpasim --agent claude --config bev
.venv/bin/python tools/alpasim_cost.py sessions/<...>                                 # score, tokens, wall time
```

The configurations are `cam`, `depseg` and `bev`. AlpaSim has no privileged track, so `gt` is refused.

## FlexFuser in place of TransFuser (config bev)

TransFuser v6 was trained on CARLA and fails on these images: it misses the car alongside and reports obstacles
that are not there. On AlpaSim, the `bev` configuration uses FlexFuser-D1 (KE:SAI), trained on real drives with
this camera rig, for the same role: road users as boxes and a bird's-eye map, through `lib/scene.py`. FlexFuser
is also a strong driver on this benchmark, so its plan is dropped inside the service and it is never sent a
route. `reins run` checks that the scene service behind the perception service is FlexFuser on AlpaSim, and
TransFuser on CARLA.

It is not a drop-in replacement. It looks ahead only (0 to 62 m; TransFuser also covers 32 m behind), gives lane
centrelines rather than markings, and no traffic lights. `reins/driver_lib_alpasim/` holds the `scene.py` and
README part that say so, and `lights.py`. FlexFuser's licence is non-commercial.

```bash
git clone -b v0.3.0 https://github.com/kesai-labs/py123d_garage.git <dir>/py123d_garage
uv venv --python 3.12 <dir>/venv_flexfuser
uv pip install --python <dir>/venv_flexfuser/bin/python -e "<dir>/py123d_garage[alpasim,train]" "protobuf<5" dataclasses-json
# then put AlpaSim's src/grpc/alpasim_grpc package in that venv's site-packages, with an
# alpasim_grpc-0.54.0.dist-info/METADATA (name and version): the package reads its own version.
# From https://huggingface.co/kesai-labs/FlexFuser, v0.3.0/flexfuser-d1-120M/posttrain, into one folder:
#   model_ema0.9998_0.pth  config.yaml  sensor_rig_nurec.yaml

<dir>/venv_flexfuser/bin/python reins/flexfuser_server.py --checkpoint <folder>/model_ema0.9998_0.pth --port 8785
SCENE_ADDR=127.0.0.1:8785 bash scripts/run_perception_server.sh      # forwards /scene to FlexFuser
```

## Traffic lights

`lib/lights.py` finds them with SAM 3, places them with Depth Pro 2, and reads the lit lamp's colour from the
pixels. It uses two front views written with every percept beside the usual ones: `CAM_TELE` (the telephoto,
28 degrees) and `CAM_LIGHTS` (90 degrees, tilted up 12). It does not say which light controls the ego's lane:
the agent decides. Its accuracy is in `reins/driver_lib_alpasim/scene.md`.

## Renderer

Always the full one: NRE with its harmonizer, and the car's hood drawn on the front camera.

The hood needs care. AlpaSim asks for it by default, but NRE leaves it out without a word when its overlay is not
in the scene root's `ego-hoods/`, which is empty in some copies of the scenes. `Alpasim_garage`'s `Stack` builds a
per-session `alpasim/scene_root` with the hood images (from `ALPASIM_PAI_ROOT` or `$ALPASIM_REPO/data/nre-artifacts/ego-hoods`),
binds the scene root and a per-stack `/tmp` into NRE's container, and refuses to start if the hood is missing.

Speed-ups that leave the images alone: no drive call during the 1.7 s replayed at the start, a scene cache of 2,
and camera images decoded only on steps the agent looks at. All six cameras are rendered: the telephoto is the
only one that resolves far traffic lights.

## What differs from CARLA

- One AlpaSim step (0.1 s) is two daemon ticks. A clip is about 360 ticks, and there is no destination.
- Score: AlpaSim's, 0 to 1. It is progress along the recorded drive divided by 0.8 (so 1.0 from 80% on), or 0
  after an at-fault collision, leaving the road, or going 4 m sideways from the recorded path. Progress stops
  counting at any collision, also when a replayed car runs into the ego from behind, and where the recording
  ends.
- Control: AlpaSim's linear MPC (`controller=default`) tracks the plan; its preset's nonlinear one swerved at
  speed. Compare scores only between runs on the same controller. The daemon's PID is not used, so
  `PID_PRESET` has no effect, and the `control` values in a reply are the daemon's unused PID output.
- Plans are smoothed for the controller: a car off its plan rejoins it over 1.5 s, and braking builds up rather
  than starting at full force.
- Route: AlpaSim announces only the section 40 to 80 m ahead (the challenge's rule). The agent gets those points,
  plus earlier ones it has not passed yet, and nothing in between.
- Pose is the runtime's egomotion, without CARLA's GNSS noise.
- Cameras are resampled by rotation from the real rig, so areas no camera saw are black (18% of `CAM_FRONT`, 40%
  of `CAM_BACK`), and `cameras.json` holds the real camera positions.
- Other road users replay the recording and do not react.
- The prompt says all this, with the body size of the scene's car (`reins/prompt.py`, `ALPASIM`).

## What a drive takes

Measured before the port to Reins, on one A100 40 GB that also held the perception services (about 20 GB in
all): 1.5 to 2.5 min to start the services and load a scene, then about 1.3 s per simulator step (the harmonizer
is most of it), 4 min for the 180 steps of a clip, and 30 s to score it. The agent's own time comes on top.

Claude Opus 5.5 in the `bev` configuration, one drive on each of 9 scenes: mean score 0.74, 6 of 9 at 1.0, $1.46
a drive (API-equivalent), 10 min a drive. The fixes listed above were developed on some of these scenes, so this
is not a held-out score.
