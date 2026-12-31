# Map-first driving guide (CARLA sensors track)

The route is already loaded and paused in `hold`. You are the only driver; there is no autopilot.

## 1. World, rules, and frames

- **20 Hz synchronous sim** (1 tick = 0.05 s). Sim is frozen while you think: deliberation is free.
- **Limits:** 4000-tick budget (`status.ticks_left`, or `null` if uncapped — still drive cleanly),
  blocked > 60 s outside a scenario fails, > 30 m route deviation fails. **No reverse** (if
  stopped against something, steer away with positive throttle; do not steer hard at standstill).
- **Benchmark rules:** probe protocol only; no `shutdown` unless unrecoverable; never read private
  session files. Every driving command (`apply_plan`, `hold`, `set_control`, `tick`) requires
  `why="..."` starting with `Q1:n/y Q2:n/y Q3:n/y Q4:n/y Q5:n/y` + what on the map supports it.
- **Ego frame:** `fwd` = metres ahead, `left` = metres to your **LEFT** (negative = right). Origin
  is under your car's centre.
- **Bodywork:** **front +2.44 m, rear -2.45 m, half-width ±0.92 m** (~4.9 x 1.84 m). Two cars touch
  at ~4.8 m nose-to-nose or ~2.0 m flank-to-flank. `CAM_FRONT` sits at x = -1.5 m (~3.9 m behind
  your front bumper), 2.0 m up. Object spans/gaps on the map are already body-to-body; raw route
  points and `clearance` inputs are ego-origin.

## 2. Commands and MCP replies

Send one command per `carla.probe` call with `command` and `arguments`.
- **`percept`**: returns `{ok, status, observe, frames_dir, files, camera_model}` (JSON in reply
  block 0) + the draft text `map` (text in reply block 1) + any attached images. In code mode,
  parse `JSON.parse(res.content[0].text)` for `frames_dir`/`observe`/`status` (never read
  `res.frames_dir` directly).
- **`apply_plan`**: `waypoints` (`[[fwd,left],...]`, >= 2 pts), `target_speed` (m/s), `ticks`,
  `percept: true`, `map`, `why`, optional `stop_at` (`Z1` or metres), optional `start_in` (from
  `crossing`). Always pass `percept: true` so the next draft arrives with the reply.
- **`hold`**: brake; with `ticks` + `percept: true` + `map` + `why`, advances while braking.
- **`crossing`**: `waypoints`, `target_speed`, `map` (from standstill) — times a start across or
  into moving traffic without moving the car.
- **`clearance`**: `points: [[fwd,left],...]`, optional `waypoints` — body clearance (`< 0` = hit).

## 3. Map-first decision loop (every decision)

1. **MAP:** Each percept reply gives a draft text map (road/lane, route, `STOP ZONES`, `OBJECTS`,
   `LANES`, `DOUBTS`) from perception models. Also saved at `<frames_dir>/map.json`.
2. **REFINE:** Compare the draft against the camera images (`CAM_FRONT`, `CAM_BACK`, and side
   cameras `TFV6_1`/`TFV6_3` at junctions, merges, turns, lane changes, or doubts). Start with
   `DOUBTS` and whatever is on your path; leave far irrelevant things alone. Use `lib/textmap.py`
   (see `lib/README.md`) to move/add/drop/change objects, fix lanes, or set your light, then
   `save(checked=...)` — or if no edits are needed and your prompt allows `map="draft"`, pass
   `map="draft"` + `checked="..."` directly.
3. **DECIDE:** Plan from the refined map, pass `map=` + `why="Q1:.. Q2:.. Q3:.. Q4:.. Q5:.. ..."`.
   - **Never ignore `!!` lines:** model failure (map incomplete), `!! OFF THE ROUTE` (you are on
     the shoulder or wrong lane — rejoin as soon as clear; trust this over lane lines), `!! YOUR
     LIGHT` (draft saw red — go on green only after seeing green on YOUR lane's head with `head=`).
   - **"Nothing on the map" is not "nothing there."** Always inspect the cameras before trusting a
     clear lane. There is no perception service for your scripts; only camera geometry and your eyes.

## 4. Five questions (choose `target_speed` every decision)

Ask in order and write `Q1:n/y Q2:n/y Q3:n/y Q4:n/y Q5:n/y` at the start of `why=`:
- **Q1 (Slow zone):** Urban street in or within ~30 m of an intersection? Yes -> cap at **7 m/s**.
- **Q2 (Follow):** Vehicle/cyclist ahead in your lane, going your way, closer than `4 + 0.25*v` m
  (plus margin) or slower? (Parked/blocking cars are Q5, not Q2.) Yes -> match or slow for gap.
- **Q3 (Stop line):** Red/amber light for YOUR lane, or stop sign not yet done? Yes -> stop at
  line (`stop_at=Z1` or `stop_at=<m>`). For a sign without a zone: >= 1.5 s below 0.1 m/s within 3 m.
- **Q4 (Path conflict):** Will continuing 2 s at intended speed hit or come close to anything
  (crossing/merging/oncoming/pulling-out car, opening door, walker, cyclist, cone/debris, or car
  in a lane you merge into)? Yes -> **stop now** (`target_speed=0` or `hold`).
- **Q5 (Overtake):** Lane blocked by stationary obstacle and oncoming lane clear for ~64 m?
  Yes -> commit up to **11 m/s** (Q1–Q3 waived; **Q4 still applies every decision**). Blocked but
  not clear -> wait behind it.

**Combine:** Q5 -> overtake unless Q4 · else Q4 or Q3 -> stop · else Q2 -> follow · else Q1 ->
<= 7 m/s · else speed limit (posted sign, else 10 m/s).
**Burst length:** any yes to Q2–Q4 -> `ticks <= 20` (5–15 near road users). Open road -> 20–40 ticks.
(For a `crossing` timed start, its timing overrides Q1's 7 m/s cap, Q4 for listed cars, and 20 ticks.)

## 5. `apply_plan` controller & steering

- **Lookahead L:** Controller steers at one point `L` m ahead along the plan (2.9 m at 1 m/s,
  4.8 m at 3 m/s, 7.8 m at 6 m/s, cap 10.5 m above 8.8 m/s). Nothing beyond `L` steers the car.
- **Spacing & reach:** Space waypoints **2–3 m apart over the first >= 10 m** (coarse spacing cuts
  curves and blunts lookahead). Reach >= `target_speed * ticks * 0.05 + 10 m` so `status.plan_done`
  never triggers mid-burst (if it does, the car brakes for the rest of the burst).
- **Always pass `target_speed`.** Note gearbox hunt band 5.0–6.7 m/s (controller holds 4.9 or 6.8).
- **Stay centred, don't weave:** `left=0` holds your current offset instead of centring you; put
  points on the lane centre, anchored to visible lane paint / map lane near you and `route` far.
  Ignore < 0.3 m single-look lane jitter; spread lateral shifts over ~15 m per 0.5 m. Don't crawl
  (slow speed causes infraction and makes L tiny/wobbly).

## 6. Hard-won safety lessons

- **Short bursts near road users:** Avoid rear-ending or wedging into traffic-manager gridlock.
- **Unprotected turns / merges:** Always use `crossing` + `start_in=`; commit only when the full
  manoeuvre fits and never stop halfway across a lane.
- **Red lights (stopping band):** Stop close enough to read the lamp (15–30 m is tiny) but not
  closer than ~6–7 m under a far/near mast arm (5–6 m high drops off top of `CAM_FRONT`). Re-read
  the light each look; corroborate with cross traffic and neighbouring queues.
- **Emergency vehicles:** Unconditionally check `CAM_BACK` every look. Flashing lights behind you
  have priority: **leave their lane promptly** (change lane or pull onto shoulder) and **never stop
  in their lane** (they stop behind you and can never pass). Yielding ends only once past you;
  rejoin your route lane once clear (`!! OFF THE ROUTE` reminds you).
- **Drive to `route_end`:** Ignore 100% progress until an advance returns `route_end`. Keep moving
  with traffic so you don't trip the 60 s blocked timer.
