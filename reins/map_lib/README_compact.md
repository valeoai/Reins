## Built-in plan checker & quick-editor (`lib/eval_plan.py` — 0 `write_script` turns)

Prefer `run_script("lib/eval_plan.py", args=[...])` over writing throwaway `plan_*.py` scripts:
```
args=[frames_dir, "--speed", "6.0", "--ticks", "18", "--mode", "auto"]            # sweeps lane/route + shifts 0,±0.5m
args=[frames_dir, "--wps", "[[4,0],[9,-1],[16,-3.5],[24,-7]]", "--speed", "5.5", "--ticks", "16", "--shifts", "0,-0.5,0.5"]
args=[..., "--drop", "V5:reflection", "--note", "V1:braking", "--checked", "CAM_FRONT: verified"]  # edits + saves map
```
Prints ranked `check_plan()` margins + copy-pasteable `wps=[[...]]`. With `--overlay auto` (default),
renders `plan_*_CAM_FRONT.png` ONLY when tight/warned (`OVERLAY: <path>`); pass `--overlay always` or `never` to override.

## Refining the text map (`lib/textmap.py`)

```python
import sys
from lib import textmap
m = textmap.load(sys.argv[1])                 # argument: frames_dir (or earlier map_*.json)
print(m.overlay("CAM_FRONT", brighten=1.0))   # PNG with map drawn on image (brighten=2.5 at night)
# Add waypoints=[[fwd,left],...] or plans={"a": ..., "b": ...} to overlay() to project your actual ±half_width_m body edges!
m.move("V2", fwd=18.5, left=-3.1)             # box centre (fwd, left)
m.change("V2", speed_mps=0.0, cls="parking")  # editable: cls,fwd,left,length_m,width_m,yaw_rel_deg,speed_mps
new = m.add("vehicle", fwd=24, left=3.4, yaw=180, speed=6, note="white van")  # returns id
m.add("obstacle", fwd=30, left=-0.5, length=0.4, width=0.4, note="cone")
m.drop("V5", "reflection")                    # also drops remembered (NOT IN THIS IMAGE) ids
m.note("V1", "emergency vehicle, flashing lights, half in my lane")
m.lanes(centre=0.4, width=3.5, left=["oncoming"], right=[])  # centre: float or [[fwd,left],...]
m.light("green", fwd=21, left=-4, head="far-side mast arm over my lane, faces me square-on")
m.say("Oncoming lane clear to bend; can pass V1 on left.")
print(m.save(checked="CAM_FRONT, CAM_BACK: V1, V2 confirmed, nothing behind"))
```

`save()` writes `map_<step>.txt` & `.json` in your code dir; its last line gives `map=<path>`.
Do not name a script `lib.py` (shadows `lib/`). `numpy` and `cv2` are installed; PIL is not.
- Kinds: `vehicle`, `parking`, `special`, `biker`, `walker`, `obstacle`, `stop_sign`, `traffic_light`.
- `yaw`: deg relative to ego (`0` = same way, `+` = left, `180` = oncoming). Omit or pass `None` if unknown.
- `m.data` is the plain dict (`map.json`). `m.text("cuts")` / `m.text("ascii")` render alternate views.

## Reading the map

Ego frame (m): `fwd` ahead, `left` + to LEFT. Object spans & gaps are **body-to-body**.
- `ROAD`: your lane, centre ahead, follow range. If NOT inside followed lane, `CAM_FRONT` decides.
- `!! OFF THE ROUTE`: route runs >=1 lane beside you for 2 looks with no turn due -> you are on the
  shoulder or wrong lane (scored outside lanes!). Trust this over lane lines; rejoin when clear.
  (`ROUTE` / `lateral_offset_m` can cut corners by up to 5 m on curves; `OFF THE ROUTE` does not.)
- `OBJECTS`: id, kind, span, lane, heading, speed, body gap, source (`both`/`TransFuser`/`SAM3`/`you`). Ids are given afresh at every look: V1 now need not be V1 before.
- `LANES`: occupied & clear stretches per lane from behind to ahead.
- `DOUBTS` / `NOT CROSS-CHECKED`: check these first on cameras. Typical errors: speeds are rough (compare two looks); distant walkers missed; SAM3-only shows near side; worn lines missed.

<!-- tfv6 -->
## Your traffic light

- `YOUR LIGHT` (TransFuser): marks **your lane's stop line** when RED/AMBER — **NOT a signal head**
  on the image, so never drop it just because no lamp sits at that spot.
- Your head hangs over YOUR lane or faces you square-on (not side-on or near-corner cross road).
  Cross-road cars moving in front of you confirm your light is red.
- When the draft says red, go on green only once you see green on YOUR head and name it:
  `m.light("green", fwd, left, head="where it hangs, why yours")`. Missing `head=` triggers `!! YOUR LIGHT`.

<!-- /tfv6 -->
<!-- flexfuser -->
## FlexFuser & traffic lights (AlpaSim)

- FlexFuser sees **ahead only** (0–62 m, ±32 m) and gives lane **centrelines** + drivable mask. Objects beside/behind come from SAM3 & single-source cameras (`CAM_FRONT_LEFT`, `CAM_FRONT_RIGHT`, `CAM_BACK_LEFT`, `CAM_BACK_RIGHT`). `REAR:` warns of closing followers; `!! ROAD EDGE` flags tight curb margin.
- Use `m.check_plan(waypoints, target_speed, ticks)` (1 ms, 0 tokens) before driving on turns/curbs to check swept 4-corner drivable clearance, object gaps, `R_min`, and spacing; open `m.overlay("CAM_FRONT", waypoints=...)` only when `check_plan` warns or `lane` is missing.
- Traffic lights come from SAM3 + Depth Pro 2 on `CAM_TELE`/`CAM_LIGHTS` — **none is marked as yours**. Open `lights_sheet.png` (especially if `tiny` or `night`), then set your lane's light via `m.light(state, fwd, left, head="where it hangs, why yours")`. No draft light != none exists; check `CAM_FRONT` or crop `CAM_TELE_full.jpg`.

<!-- /flexfuser -->
<!-- lidar -->
## The LiDAR check

Draft checked against same-tick LiDAR out to 40 m. `[..., LiDAR]` = returns inside box. Empty
TransFuser boxes in clear view are removed (noted in `NOTES`); far/occluded boxes keep old labels.
`X` `[LiDAR]` = road obstacle seen only by LiDAR (near outline only, under `DOUBTS`): check cameras
and `change` or `drop`. `NOTES` flags `NOT IN THIS IMAGE` cars LiDAR still sees.

<!-- /lidar -->
<!-- tracks -->
## Tracked road users & `crossing` / `start_in`

TransFuser runs ~2 Hz during commands to link boxes:
- Numbered ids (`V12`) persist across looks (lost >1.6 s may get new id). Letter ids (`Va`,`Xa`) are
  untracked (single look).
- Speed provenance: `(measured over X s)` / `(Xs)` = reliable for timing; `(a guess from one image)`
  / `(1img)` can be off 2–4 m/s (re-look 0.5 s later before timing); `(flow)` = estimated from cars
  ahead in lane; `standing still` says nothing about the next second.

Use `crossing` + `start_in` from standstill for every unprotected left turn, merge into traffic, or
unsignalised crossing:
```
probe command="crossing" arguments={waypoints: [[1.5,0],...], target_speed: 6.8, map: "..."}
```
`waypoints`: whole crossing to ~8 m into exit lane. Nothing moves; daemon simulates your launch +
all map bodies and returns:
- **start times** (`start_in=14 ...`): go with `apply_plan` using the SAME `waypoints`, `target_speed`,
  `start_in=14`, and enough `ticks` (counted from start) for the whole crossing. Overrides Q1 7 m/s,
  Q4 for listed cars, and 20-tick cap (lights, stop signs, walkers still apply).
- **alternative path** (tighter/faster): check kerbs/islands on cameras first.
- **better waiting place** (~3 m short of traffic lane, >=0.5 m clearance): go with its `stop_at`,
  no farther, then ask again. `DO NOT MOVE UP` = stay put.
- **no start now**: `hold ticks=10 percept=true`, refine, ask again often (windows are brief).
- **`WAITING DOES NOT HELP HERE`**: tighten turn (5–7 m radius) or enter closer. **`WHERE IT ENDS`**:
  check exit lane paint — path may end in oncoming lane.
- Unknown speeds are assumed to match lane flow; fix with `m.change(..., speed_mps=..)` (or `0` if
  camera shows car stopping at its own light/sign). Drop gone `NOT IN THIS IMAGE` cars.
- Guard watches traffic during `start_in` and aborts (`reason: aborted`, `abort_below=0.2 m`) if a
  conflict develops — normal; re-look and ask again. If a static false positive keeps aborting and
  cameras show room, fix/drop it or pass `abort_below=0`.
- **Joining a lane:** cars do not brake for you — take lane speed promptly and extend waypoints past
  `ticks`; if `reason: plan_end` fires while rolling, send next plan along lane immediately (do not hold).

<!-- /tracks -->
<!-- stop zones -->
## Stop signs: `STOP ZONES` and `stop_at`

Replaces Q3 stop-sign rules whenever a zone is on the map (red/amber lights unchanged). `Z1, Z2...`
mark the road area where the stop counts (NOT the pole). Zones keep their id from look to look; object ids (V1, ...) do not.
States: `NOT DONE` (owe stop unless a traffic light governs your lane there), `DONE` (settled),
`PASSED` (behind you — do not stop), `NO STOP OWED HERE` (traffic light decides), `DOUBTFUL` /
another road's (check cameras).
Zones are fixed (`save()` preserves them; do not `add` pole if zone exists; use `m.note("Z1", ...)`
to disagree). No zone != no sign (check cameras; if missed, `add` + `stop_at=<m>` with 1.5 s hold).
Use `apply_plan` with `stop_at="Z1"` (or `stop_at=12.5` for front bumper 12.5 m ahead along plan)
and approach `target_speed` (not 0; braking is automatic to ~0.3 m; stops 1.5 s -> `reason: stopped_at`;
check `status.stop_at.to_go_m` and keep looking every 20 ticks — `stop_at` sees no traffic).

<!-- /stop zones -->
## Checks & geometry helpers

```python
m.gap("V1")                               # current body-to-body gap (m)
m.along([[5,0],[10,0.5],[15,1.5]])        # [(closest gap, id)] assuming objects static
from lib import camera, zoom, lanes
c = camera.load(frame_dir)["CAM_FRONT"]   # CAM_FRONT_full.jpg intrinsics
c.ground_point(u, v)                      # (fwd, left) on flat road (~good to 25 m)
c.to_pixel(fwd, left, up=0.0)             # (u, v) or None
zoom.crop(frame_dir, "CAM_FRONT", (x0, y0, x1, y1), scale=4, brighten=2.5)
zoom.around(frame_dir, "CAM_FRONT", fwd=25, left=-3.5, size_m=6)
lanes.markings(frame_dir)                 # paint lines/centre_left/width (ignore if centre_left is None)
```
