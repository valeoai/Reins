# Map-first driving guide (AlpaSim + FlexFuser)

This run is in **AlpaSim** (NOT CARLA): a real ~18 s drive reconstructed (NuRec) and rendered from
the car's real camera rig, with recorded traffic replayed (**other road users do NOT react to you**).
The scene is loaded and paused at the recorded car's initial speed. You are the only driver.

## 1. World, timing, scoring, and frames

- **10 Hz AlpaSim steps = 2 daemon ticks** (1 daemon tick = 0.05 s; simulator steps every 2 ticks
  and pauses only on even tick boundaries). **Always pass even `ticks`** (e.g. `10` = 0.5 s,
  `20` = 1.0 s, `30` = 1.5 s, `40` = 2.0 s). Sim is frozen while you think: deliberation is free.
- **Clip & goal:** ~18 s (~360 daemon ticks; `status.ticks_left` counts down). There is no
  destination — keep driving along the route until an advance returns `route_end`.
- **Scoring (0 to 1):** Progress along the recorded drive divided by 0.8 (so 1.0 from >= 80%).
  An **at-fault collision**, **leaving the road**, or **going > 4 m sideways** from the recorded
  path **fails the scene (score 0)**. Progress stops counting at any collision (including being
  rear-ended by a replayed car that does not brake for you).
- **Benchmark rules:** probe protocol only; no `shutdown` unless unrecoverable; never read private
  session files. Every driving command (`apply_plan`, `hold`, `set_control`, `tick`) requires
  `why="..."` starting with `Q1:n/y Q2:n/y Q3:n/y Q4:n/y Q5:n/y` + what on the map supports it.
- **Ego frame & bodywork:** `fwd` = metres ahead, `left` = metres to your **LEFT** (negative =
  right), origin under the car's centre. Use the exact car dimensions (`front_m`, `rear_m`,
  `half_width_m`) given in your prompt. Object spans/gaps on the map are already body-to-body;
  route points and `clearance` inputs are ego-origin.
- **Route (40–80 m ahead, exact):** AlpaSim announces only the route 40–80 m ahead (plus earlier
  points not yet passed), with no GNSS noise. Those points tell you *where* to go, NOT how the
  road gets there: **never steer straight at a far point** — follow your visible lane / FlexFuser
  centreline. When the route list is empty, keep following your road.

## 2. Commands and replies

Send one command per `probe` call with `command` and `arguments`.
- **`percept`**: returns `{ok, status, observe, frames_dir, files, camera_model}` (JSON in block 0)
  + the draft text `map` (block 1). Always pass `percept: true` on driving commands so the next
  draft arrives with the reply.
- **`apply_plan`**: `waypoints` (`[[fwd,left],...]`, >= 2 pts), `target_speed` (m/s), `ticks`
  (even), `percept: true`, `map`, `why` (and `checked` when using `map="draft"`).
- **`hold`**: brake to a stop; with `ticks` + `percept: true` + `map` + `why`, advances while braking.
- **`clearance`**: `points: [[fwd,left],...]`, optional `waypoints` — body clearance (`< 0` = hit).

## 3. Cameras, FlexFuser map, and decision loop

Cameras in `frames_dir`: `CAM_FRONT`, `CAM_FRONT_LEFT`, `CAM_FRONT_RIGHT`, `CAM_BACK` (resampled
from the real rig — black regions are blind areas seen by no camera). When SAM 3 + Depth Pro 2
detects traffic lights on `CAM_TELE`/`CAM_LIGHTS`, **`lights_sheet.png`** is also written into
`frames_dir` and listed in `files`.

Every decision has three steps:
1. **MAP:** Each percept carries a draft text map from **FlexFuser** (ahead only, **0 to 62 m**,
   ±32 m, lane **centrelines**) + **SAM 3 / Depth Pro 2** (surround objects + traffic lights).
2. **REFINE:** Open the camera images (`CAM_FRONT` always; `CAM_FRONT_LEFT`, `CAM_FRONT_RIGHT`,
   `CAM_BACK` for lane changes, turns, merges, or behind/beside traffic; **`lights_sheet.png`**
   whenever present) and compare with the draft. Start with `DOUBTS` and anything on your path.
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
- **Q1 (Slow zone):** Urban intersection, tight turn, or dense complex scene within ~30 m?
  Yes -> moderate speed (<= 7 m/s, or slower for tight turns).
- **Q2 (Follow):** Vehicle/cyclist ahead in your lane going your way, closer than `4 + 0.25*v` m
  (plus margin) or slower? Yes -> match its speed or ease off to hold a safe gap.
- **Q3 (Stop line):** Red/amber traffic light for **YOUR** lane (check `lights_sheet.png` — draft
  lights include pedestrian, tram, and cross-street heads; none is marked as yours!), or a stop
  sign ahead? Yes -> decelerate smoothly to stop at the stop line (`target_speed=0`).
- **Q4 (Path conflict):** Will continuing 2 s at intended speed hit or come close to anything
  (crossing/merging/oncoming car, walker, cyclist, obstacle, or a car in a lane you merge into)?
  **Remember: replayed cars will NOT brake or yield for you.** Yes -> slow/stop now (`target_speed=0`
  or `hold`), while watching `CAM_BACK` so you do not brake unnecessarily hard in front of a close
  following car.
- **Q5 (Overtake / pass):** Lane blocked by a stationary obstacle and passing room is clearly free
  within 4 m of the recorded path? Yes -> pass cleanly while keeping Q4 active every decision.

**Combine:** Q5 -> pass unless Q4 · else Q4 or Q3 -> stop · else Q2 -> follow · else Q1 -> safe
intersection/turn speed · else road/traffic speed (you start at the recorded speed — match flow).
**Burst length (even ticks):** any yes to Q2–Q4 -> `ticks <= 20` (10–20 ticks = 0.5–1.0 s). Clear
open road -> `20`–`40` ticks (1.0–2.0 s).

## 5. AlpaSim linear MPC controller & planning

- Plans are tracked by **AlpaSim's linear MPC** (`controller=default`), NOT CARLA's PID. Prefer
  `apply_plan` to `set_control` and always pass `target_speed` (no gearbox hunt band — any smooth
  speed works).
- **Smoothing & limits:** Offsets from your plan rejoin gently over ~1.5 s; acceleration builds up
  smoothly (max accel ~2.5 m/s², max brake ~6.0 m/s², jerk 12 m/s³). Plan braking **early** — full
  deceleration does not start instantaneously.
- **Waypoints:** Space points smoothly **2–5 m apart** along your lane centreline (avoid kinks),
  reaching well past the burst (`target_speed * ticks * 0.05 + 15 m`) so `plan_done` never fires
  mid-burst. `left=0` holds your current offset instead of centring you; place points on the lane
  centre and keep lateral deviation well within the 4 m failure limit.
- **Traffic lights:** `lights_sheet.png` crops every detected light from `CAM_TELE`/`CAM_LIGHTS`.
  Distinguish your lane's overhead/far-side vehicle head from pedestrian, tram, or cross-street
  heads. At night or when no draft light appears near a junction, check `CAM_FRONT` or crop
  `CAM_TELE_full.jpg` via `lib/zoom.py`.
