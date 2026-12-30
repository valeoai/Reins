# Map-first driving guide (AlpaSim + FlexFuser)

This run is in **AlpaSim** (NOT CARLA): a real ~18 s drive reconstructed (NuRec) and rendered from
the car's real camera rig, with recorded traffic replayed (**other road users do NOT react to you**).
The scene is loaded and paused at the recorded car's initial speed. You are the only driver.

## 1. World, timing, scoring, and frames

- **10 Hz AlpaSim steps = 2 daemon ticks** (0.05 s/tick; pauses on even ticks). **Always pass even
  `ticks`** (`10`=0.5 s, `20`=1.0 s, `30`=1.5 s, `40`=2.0 s). Sim freezes while you think.
- **Clip & goal:** ~18 s (~360 ticks; `status.ticks_left`). Keep driving along the route until
  `route_end`.
- **Scoring (0–1):** Progress along recorded drive / 0.8 (`1.0` at >= 80%). **At-fault collision**,
  **leaving the road**, or **> 4 m sideways** from the recorded path **fails (0)**. Progress stops
  at any collision (including rear-ends by non-reactive replayed cars).
- **Rules:** probe protocol only; no `shutdown` unless unrecoverable; never read private files.
  Every driving command requires `why="Q1:n/y Q2:n/y Q3:n/y Q4:n/y Q5:n/y <map evidence>"`.
- **Ego frame & body:** `fwd` ahead, `left` LEFT (`-` right), origin at car centre. Use the prompt's
  `front_m`, `rear_m`, `half_width_m`. Object spans/gaps are body-to-body; route & `clearance` are
  ego-origin.
- **Route (world goal memory, exact):** New goals arrive 40–80 m ahead and accumulate in world
  coords as you drive, giving the exact near corridor once reached (**never steer straight at a far
  initial point** — follow your visible lane / FlexFuser centreline). Empty list -> follow road.

## 2. Commands and replies

Send one command per `probe` call with `command` and `arguments`.
- **`percept`**: returns `{ok, status, observe, frames_dir, files, camera_model}` (JSON in block 0)
  + the draft text `map` (block 1). Always pass `percept: true` on driving commands so the next
  draft arrives with the reply.
- **`apply_plan`**: `waypoints` (`[[fwd,left],...]`, >= 2 pts), `target_speed` (m/s — always name it
  `target_speed`, never `speed`), `ticks` (even), `percept: true`, `map`, `why` (and `checked` when
  using `map="draft"`).
- **`hold`**: brake to a stop; with `ticks` + `percept: true` + `map` + `why`, advances while braking.
- **`clearance`**: `points: [[fwd,left],...]`, optional `waypoints` — body clearance (`< 0` = hit).

## 3. Cameras, FlexFuser map, and decision loop

Cameras in `frames_dir`: `CAM_FRONT`, `CAM_FRONT_LEFT`, `CAM_FRONT_RIGHT`, `CAM_BACK_LEFT`,
`CAM_BACK_RIGHT` (single-source un-stitched real rig views — black borders are outside the lens FOV;
`CAM_BACK_LEFT` and `CAM_BACK_RIGHT` overlap directly behind you with no blind seam). When SAM 3 +
Depth Pro 2 detects traffic lights on `CAM_TELE`/`CAM_LIGHTS`, **`lights_sheet.png`** is written into
`frames_dir` and listed in `files`.

Every decision has three steps:
1. **MAP:** Each percept carries a draft text map from **FlexFuser** (ahead only, **0 to 62 m**,
   ±32 m, lane **centrelines** + drivable mask) + **SAM 3 / Depth Pro 2** (surround objects + rear
   closing alerts `REAR:` + traffic lights). Header shows current speed `v` and recorded start `v0`.
2. **REFINE:** Open the camera images (`CAM_FRONT` always; `CAM_FRONT_LEFT`, `CAM_FRONT_RIGHT`,
   `CAM_BACK_LEFT`, `CAM_BACK_RIGHT` for lane changes, turns, merges, or traffic; **`lights_sheet.png`**
   whenever present) and compare with the draft. Start with `!!` alerts (`!! ROAD EDGE`), `REAR:`, and
   `DOUBTS`. Note: FlexFuser's 0.25 m grid can jitter on snow/faint edges — stay aligned behind a
   lead car in your lane rather than shifting onto a shoulder/bike strip for a FlexFuser offset.
   - If **no edits** are needed and your prompt allows the fast path, pass `map: "draft"` and
     `checked: "<views opened, what you found>"` directly on `apply_plan` / `hold`.
   - If **edits ARE needed** (move/add/drop/change objects, fix lanes, or set your light), run a
     script using `lib/textmap.py` (`lib/README.md`) and pass its saved `map_<step>.txt`.
3. **DECIDE:** Choose your plan from the map and pass `map=` + `why="Q1:.. Q2:.. Q3:.. Q4:.. Q5:.. ..."`.
   - **Never ignore `!!` lines** (model failure means that part of the map is missing, not empty;
     `!! OFF THE ROUTE` means rejoin the route's lane as soon as clear).
   - **"Nothing on the map" is not "nothing there."** FlexFuser sees ahead only (0–62 m); always
     inspect the cameras before trusting an empty stretch or changing lanes.

## 4. Five questions (choose `target_speed` every decision)

Write `Q1:n/y Q2:n/y Q3:n/y Q4:n/y Q5:n/y` at the start of `why=`:
- **Q1 (Slow zone):** Tight turn, roundabout, ramp curve, or busy junction entry?
  Yes -> moderate speed (`<= 7 m/s`, or `4–6 m/s` for tight turns/roundabouts) **beginning ~25–35 m
  before entry — do NOT bleed from 12–18 m/s down to `<= 7 m/s` 50–80 m early on green/clear
  approaches**, or a non-reactive replayed car behind you will rear-end you.
- **Q2 (Follow):** Vehicle/cyclist ahead in your lane going your way, closer than `4 + 0.25*v` m
  (plus margin) or slower? Yes -> match its speed or ease off to hold a safe gap.
- **Q3 (Stop line):** Red/amber traffic light for **YOUR** lane (check `lights_sheet.png` — draft
  lights include pedestrian, tram, and cross-street heads; none is marked as yours), or stop sign?
  Yes -> decelerate smoothly to **~2–3 m before the stop line / crosswalk** (do not stop 8–10 m
  short and sit there, forfeiting progress).
- **Q4 (Path conflict):** Will continuing 2 s at intended speed hit or come close to anything
  (crossing/merging/oncoming car, walker, cyclist, obstacle, or lane-change conflict)? **Replayed
  cars do NOT brake or yield for you.** Yes -> slow/stop now (`target_speed=0` or `hold`), while
  checking `REAR:` alerts and `CAM_BACK_LEFT`/`CAM_BACK_RIGHT` so you do not brake needlessly in
  front of a close follower.
- **Q5 (Overtake / pass):** Lane blocked by a stationary obstacle with clear passing room within
  4 m of the recorded path? Yes -> pass cleanly while keeping Q4 active every decision.

**Combine:** Q5 -> pass unless Q4 · else Q4 or Q3 -> stop · else Q2 -> follow · else Q1 -> safe
turn/junction speed · else flow speed (recover briskly to `v0` or surrounding arterial speed, e.g.
12–15 m/s on wide clear roads — never crawl at 8–9 m/s when `REAR:` or rear cameras show closing
traffic).
**Burst (even ticks):** sharp turn (`R < 15 m`) / conflict -> **`ticks = 14–16`**; moderate turn
(`R = 15–30 m`) -> **`18–20`**; turn exit / curve / `v >= 14 m/s` -> **`20–24`**; open straight ->
`24–40` (or resume `flexfuser_cruise(max_ticks=1800, percept=true)` once centered). Daemon clamps
sharp turns `<= 16`, moderate `<= 20`, curves/`v >= 14` `<= 24`. Never drive through `OFF-MASK` or
`high lat accel` without slowing down or fixing waypoints first.

## 5. AlpaSim linear MPC controller & planning

- **Linear MPC (`controller=default`), not CARLA PID:** Prefer `apply_plan` (always pass `target_speed`).
  Max accel ~3.0 m/s², max brake ~6.0 m/s², jerk 12 m/s³ (~0.5 s brake ramp).
- **Waypoints & `lib/eval_plan.py`:** Space points 2–4 m apart (`>= 0.6 m`, length `>= target_speed*ticks*0.05 + 15 m`),
  aligned with route crosses (< 3.5 m drift). On turns/curbs/passes, run `run_script("lib/eval_plan.py",
  [frames_dir, "--speed", "...", "--ticks", "...", "--mode", "auto"])` (supports `--wps`, `--shifts`, `--drop`,
  `--note`, `--checked`) in ONE turn instead of writing throwaway `plan_*.py` scripts. Open its overlay PNG
  (`MediaResolution="medium"`) ONLY when `OVERLAY: <path>` is printed.
- **Divided roads, 90° turns & parked-car streets:** On a left turn onto a divided road, keep any
  centre median on your LEFT. On a tight 90° corner, pick a wide-swing arc (`+0.5/+1.0 m` left on
  right turns; `-0.5/-1.0 m` right on left turns) on `plan_auto_CAM_FRONT.jpg` so the inside rear
  wheel clears the curb. Center between parked cars on narrow streets (don't hug side stripes);
  never mount a curb for a sidewalk pedestrian — slow down in-lane.
- **Traffic lights:** `lights_sheet.png` crops every detected light from `CAM_TELE`/`CAM_LIGHTS`.
  Distinguish your lane's overhead/far-side vehicle head from pedestrian, tram, or cross-street
  heads. At night or when no draft light appears near a junction, check `CAM_FRONT` or crop
  `CAM_TELE_full.jpg` via `lib/zoom.py`.
