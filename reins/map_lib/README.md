# Refining the text map (map-first sessions)

Every percept gives you a **draft** text map of the scene. Perception models made it; they miss
things, misplace things, and cannot tell you what matters. Your job at each decision: compare it
with the camera images, correct it with code, read the result, decide from it.

```python
import sys
from lib import textmap                       # your script lives next to lib/
m = textmap.load(sys.argv[1])                 # argument: the percept's frames_dir
print(m.overlay("CAM_FRONT"))                 # a PNG with the map drawn on the image: open it and check
m.move("V2", fwd=18.5, left=-3.1)             # (fwd, left) = centre of its box
m.change("V2", speed_mps=0.0, cls="parking")  # also length_m, width_m, yaw_rel_deg
new = m.add("vehicle", fwd=24, left=3.4, yaw=180, speed=6, note="white van, draft missed it")   # returns its id
m.add("obstacle", fwd=30, left=-0.5, length=0.4, width=0.4, note="cone, first of a row of four")
m.drop("V5", "a reflection in a shop window")
m.note("V1", "police car, blue lights on, stopped half in my lane")
m.lanes(centre=0.4, width=3.5, left=["oncoming"], right=[])   # your lane and the lanes beside it, nearest first
m.light("red", fwd=21, left=-4, head="far-side mast arm over my lane")   # YOUR light, at its head; replaces the draft's
m.say("Oncoming lane is free to the bend; I can pass V1 on its left.")
print(m.save(checked="CAM_FRONT, CAM_BACK: V1 and V2 sit on their cars, nothing behind"))
```

`save()` writes `map_<step>.txt` in your code dir and returns the refined map as text; its last line
is the path to pass as `map=...`. A moving command is refused without a refined map of the current step.
Do not name your own file `lib.py`: the `lib/` package would shadow it. numpy and cv2 are there, PIL is not.

- Kinds: `vehicle`, `parking`, `special` (emergency), `biker` (any two-wheeler), `walker`, `obstacle`,
  `stop_sign`, `traffic_light`. `yaw`: degrees relative to you, 0 = facing your way, + = turned left, 180 = facing you.
- `yaw`, `speed`: leave out what one look cannot tell (`change("V2", speed_mps=None)` un-sets one); the map then
  says so. SAM3-only vehicles have neither.
- `lanes(centre=...)`: the left offset of your lane's centre beside you, or points `[[fwd, left], ...]` along it
  (points that start up to 12 m ahead are extended back to you, and the map says that it is an estimate).
- Long output is cut in the middle by the code tool: then open the saved .txt file itself.
- `overlay(cam, brighten=2.5)` for night scenes; pass `waypoints=[[fwd,left],...]` or `plans={"a": ..., "b": ...}`
  to project candidate paths WITH the car's left and right body edges (`±half_width_m`) onto any camera so you can
  check curb/island clearance before turning. A second overlay or zoom of the same camera overwrites the first file
  unless you pass `out="name.png"`.

You can do it your own way: `m.data` is a plain dict (the same as `frames_dir/map.json`), and the
refined map is just a text file that starts with `MAP step=<n>` and has a line `CHECKED: <views, what
you found>`. Add any text you like. `textmap.load("<your code dir>/map_00120.json")` reopens an earlier one.

## Reading the map

Ego frame, metres: `fwd` ahead of you, `left` to your LEFT (negative = right), origin on the road under
the centre of your car. Object spans are of the bodywork, so they compare directly with your own body.

- `ROAD`: your lane, where its centre goes ahead, how far it was followed. If it says your car is NOT
  inside the lane it follows, decide from CAM_FRONT which lane you are in.
- `!! OFF THE ROUTE`: the route has run a lane or more to one side of you on two readings in a row, and no turn
  is due. You are not in the route's lane, whatever the lane lines say. Move back to it as soon as nothing blocks it.
  A pull-over to yield (an emergency vehicle) puts you on the shoulder, which is not a lane and is scored as outside
  the lanes: rejoin the route's lane once the vehicle has passed. Trust this line over the lane lines: the draft and
  the paint can both count the shoulder as a lane. It is read where the route is exact, curves included. `ROUTE`
  and `lateral_offset_m` are not: between the route's own points, which can be 50 m apart, they cut inside a curve
  by up to 5 m.
- `OBJECTS`: id, kind, span, lane, heading, speed, gap to your bodywork, and which model saw it
  (`both`, `TransFuser`, `SAM3`, or `you`). Ids are given afresh at every look: V1 now need not be V1 before.
- `LANES`: each lane read from behind you to ahead, occupied and clear stretches. `CUTS` and `GRID`
  are other layouts of the same map: `m.text("cuts")`, `m.text("ascii")`.
- `DOUBTS`: what only one model saw, or where two disagree. Check these first. `NOT CROSS-CHECKED` means
  a single model made the whole map, so every object on your path needs a look, and so does every
  empty stretch: draft vehicles that are not there and real ones it missed both happen.

Typical errors: speeds are rough (compare two looks); pedestrians far away are missed; SAM3-only
objects show only their near side; lane lines are missed when worn; the map never says what a vehicle
is about to do or whose turn it is.

<!-- tfv6 -->
## Your traffic light

- `YOUR LIGHT, as TransFuser reads it: RED; where your lane stops for it: fwd 1.2..4.6`: TransFuser's reading of
  the light that applies to your lane, drawn at your lane's stop line, and only when it is red or amber. It is not a
  signal head: there is nothing to find on the image there, so do not drop it for that.
- `light: red at fwd 1.0, left -1.0, in your lane (a stop line on TransFuser's road map ...)`: a stop line and its
  colour on TransFuser's road map, with the lane it is in. One in your lane is the same reading as the box.
- Your head is the one over your lane, or the one facing you square-on. A head you see side-on, or on the near
  corner for the cross road, is not yours. Cars from the side road crossing straight in front of you mean your
  light is red.
- When the draft says red for your lane, go on green only once you see green on your lane's head, and name it:
  `m.light("green", fwd, left, head="where it hangs, why it is yours")`. A refined map that says green (or drops
  the light) without `head=` gets a `!! YOUR LIGHT` line.

<!-- /tfv6 -->

<!-- flexfuser -->
## FlexFuser & traffic lights (AlpaSim)

- FlexFuser looks **ahead only** (0 to 62 m, 32 m to each side) and gives lane **centrelines** and a drivable mask.
  Objects beside or behind you come from SAM 3 and the single-source side/back cameras (`CAM_FRONT_LEFT`, `CAM_FRONT_RIGHT`,
  `CAM_BACK_LEFT`, `CAM_BACK_RIGHT`). `REAR:` warns of closing rear followers; `!! ROAD EDGE` flags tight curb clearance.
- Run `m.check_plan(waypoints, target_speed, ticks)` (1 ms, 0 tokens) before turning or driving close to a curb to verify
  swept 4-corner drivable clearance, object gaps, curvature, and spacing; call `m.overlay("CAM_FRONT", waypoints=...)` when
  `check_plan` warns or no lane centreline is found.
- Traffic lights in the draft come from SAM 3 + Depth Pro 2 on `CAM_TELE` (28 deg telephoto) and `CAM_LIGHTS`
  (90 deg tilted up). **None is marked as yours**: pedestrian, tram and cross-street lights come back too, and at
  night glowing signs or tail lights can slip in.
- When lights are found, the harness writes an enlarged contact sheet `lights_sheet.png` into `frames_dir` — open
  it before trusting a colour (especially when a line says `tiny: look` or `night`), then set your own lane's light
  with `m.light(state, fwd, left, head="where it hangs, why it is yours")`. No light in the draft is not proof that
  there are none: inspect `CAM_FRONT` or crop `CAM_TELE_full.jpg` near a junction.

<!-- /flexfuser -->

<!-- lidar -->
## The LiDAR check

The harness checks the draft against a LiDAR scan of the same tick, out to 40 m. `[TransFuser, LiDAR]` (or
`[both, LiDAR]`) means the LiDAR has returns inside that box: something stands there. A box TransFuser drew where the
LiDAR sees nothing, in clear view and with nothing standing near it either, is taken off the draft, and `NOTES` says
where; a box farther away (beyond 20 m for a pedestrian or a cyclist), hidden behind something, close to other returns
or right beside you keeps its old label. An `X` obstacle marked `[LiDAR]` stands on the road and no camera model
reports it: you get only its outline as seen from your side, with no kind, heading or speed. It is under `DOUBTS`:
look at it on the cameras, then `change` or `drop` it. `NOTES` names the cars under `NOT IN THIS IMAGE` that the LiDAR
still sees where they should be.

<!-- /lidar -->
<!-- tracks -->
## Road users are followed between looks: ids and speeds

TransFuser is also asked about twice a second while a command runs, and its boxes are linked:

- **A number stays with its road user**: `V12` at this look is `V12` at the next one, for as long as it is not lost
  from view for more than about 1.6 s. Letters (`Va`, `Vb`, `Xa`, `Ta`) are names for this look only: untracked objects (things only SAM 3 or LiDAR saw, obstacles, lights, and what you add).
- **Where a speed comes from is written beside it.** `11.2 m/s (measured over 2.5 s)` comes from how far it moved:
  use this one for timing. `9.1 m/s (a guess from one image)` is often off by 2 to 4 m/s either way: before you
  time a gap against such a car, look again half a second later.
- `about 11 m/s (as measured for the cars before it in its lane)`: too far away (beyond 40 m) or too new to measure.
- `standing still for 4 s`: it has not moved for that long. It says nothing about the next second.
- A new number can also be the same car after it was hidden (behind another one, in fog), and a car that drops out of
  the list has not necessarily gone: expect it where its speed would have taken it.

## Crossing or joining moving traffic: `crossing` and `start_in`

Use them for every left turn across oncoming cars, every turn into a road with traffic, and every road you cross
without a green light of your own. From standstill:

```bash
python -m reins.client crossing 'waypoints=[[1.5,0],[3,0.2],...]' target_speed=6.8 map=<code dir>/map_00812.txt
```

`waypoints`: the whole crossing, up to about 8 m into the exit lane (in quotes: the shell reads `[[` itself). Nothing moves. The daemon drives your car (its measured
launch and steering) and everybody on the refined map forward in time, body to body, and answers with one of:

- **start times**: `start_in=14 (0.7 s from now; 10 to 18 works): V3 passes before you, 0.8 m; V11 comes after you, 1.1 m`;
- **another path to the same exit** that has a start when yours has none (a tighter turn, a higher speed): check it on the
  cameras before you take it, since the daemon does not know kerbs and islands;
- **a better place to wait**: nose about 3 m short of the first lane with traffic. Farther back, the crossing takes longer than
  you can see cars coming; closer, you have no run-up and cross the lane at walking pace. It names only a place where the
  passing cars keep 0.5 m from your body, even if you stop a little askew. Go there with the `stop_at` it gives, no farther,
  then ask again. `DO NOT MOVE UP` means no place ahead keeps that room: do not creep forward on your own;
- **no start now**: `hold ticks=10 percept=true`, refine, ask again. In steady traffic a start comes up about every few seconds and
  is open for a fraction of a second, so ask often. Do not wait for a "big" gap: the answer says how far apart the cars are.

- **`WAITING DOES NOT HELP HERE`**: your path is in a lane for longer than any gap between its cars is open. Change the path: a
  tighter turn (5 to 7 m radius), entered from close by;
- **`WHERE IT ENDS`**: the path ends beside your route line, so perhaps in the lane of oncoming cars. Measure the exit lane on its
  paint before you go. The right gap does not help if the path ends in the wrong lane.

It also says what it had to assume: a car whose speed or heading is not known is taken to drive with the traffic of its lane,
or to stand if none was seen there. Settle that with `m.change(id, speed_mps=.., yaw_rel_deg=..)` before you go; a speed you
leave out is not "standing".

It is advice; you decide. For a start it names, its timing replaces three rules of the guide: the 7 m/s cap at intersections
(Q1), the stop for the cars it lists (Q4), and the limit of 20 ticks. Red lights, stop signs (Q3), pedestrians and everything
it does not list stay as in the guide. If you go:

```bash
python -m reins.client apply_plan waypoints=<the same> target_speed=<the same> start_in=14 ticks=60 percept=true map=... why="..."
```

- The car stands for `start_in` ticks and then drives. `ticks` counts from the start: give enough for the whole crossing.
- While it waits and drives, the traffic is watched several times a second, with your corrections of the map. If a car is now
  going to come closer than 0.2 m (`abort_below=`), the car brakes: `reason: aborted`, with the cause. That is normal. Look,
  and ask for a new start. Once it can no longer stop short of the traffic it drives on. If the same standing thing aborts it again and the
  cameras show room, correct its box, drop it, or give `abort_below=0`.
- A slow car is taken to stop where cars before it stood in its lane (the answer says so), else to drive on. If the cameras
  show that it will stop at its own sign or light, `m.change(id, speed_mps=0)`; the guard then takes your word for it, so look
  closely.
- **Joining a lane** (a right turn into traffic, pulling out): cars there do not brake for you. Take the speed of that lane as
  soon as you are in it, and give waypoints well beyond the end of `ticks`. If the path of a timed start is driven to its end, the burst ends early
  with `reason: plan_end` while the car still rolls: give the next plan along the lane at once, do not hold or stop there.
- What the check cannot know: lights and priority, cars that turn or set off after you asked, pedestrians who step out, and
  anything missing from your map. Add what you see (`m.add`), drop ghosts (`m.drop`): the check uses the map you `save()`. That goes for the
  cars under `NOT IN THIS IMAGE` too: `crossing` takes them to have driven on, so drop those that the cameras show are gone.

<!-- /tracks -->
<!-- stop zones -->
## Stop signs: `STOP ZONES` and `stop_at`

For a stop sign with a zone on the map, this section replaces the stop-sign part of Q3 in the guide (its line, its
3 m, its `target_speed=0`, and keeping the memory yourself). Red and amber lights stay as in the guide.

A stop for a stop sign is judged on a piece of road in your lane, the **stop zone**. The sign's pole stands
somewhere else, often metres farther on. The map lists the zones as `Z1`, `Z2`, ... with the place of their
centre, measured at every look and remembered in between, also when the cameras no longer report it, which is
normal once you stand at it. Zones keep their id from look to look; object ids (V1, ...) do not.

What the line says is the answer to "do I still owe a stop?":

- `NOT DONE`: yes, unless the cameras show a traffic light for your lane there: then the light decides. A full stop a few metres short does not count; the line then says how far off it was.
- `DONE`: no. The stop sign is settled. A red light or traffic with priority still holds you as always.
- `PASSED`: it is behind you and there is no reverse. Do not stop for it any more.
- `NO STOP OWED HERE`: a traffic light stands there. Obey the light: stop on red, do not stop on green.
- `DOUBTFUL`, or "another road's": look at the cameras and decide.

You cannot move, change or drop a zone, and `save()` writes its lines as they are: a refined map without them is
refused, also one you write by hand. If you disagree, `m.note("Z1", "...")` and decide accordingly. Do not `add`
the pole as a stop sign when there is a zone for it. **No zone on the map does not mean no stop sign** (a map made
by SAM 3 alone never has zones). If you see one on the cameras, `add` it and stop with `stop_at=<metres>` at its line.
For that one Q3 holds: stand 1.5 s, and remember yourself that you did.

`stop_at` on `apply_plan` brakes to a point by itself:

```bash
python -m reins.client apply_plan 'waypoints=[[3,0],[6,0.1],[9,0.2]]' target_speed=4 stop_at=Z1 ticks=20 \
    percept=true map=<code dir>/map_00080.txt why="Q3:y. refined map: Z1 at 8.2 m not done; stop there"
```

- `stop_at=Z1`: stands where the stop counts. Lead the waypoints through the zone, along your lane.
- `stop_at=12.5`: your **front bumper** comes to rest 12.5 m ahead of your origin, measured along the plan. For a
  light's stop line, a queue, or a sign without a zone. Give waypoints up to there: beyond your last one the plan
  goes on straight.
- `target_speed` is the speed of the approach (not 0). Slowing down and braking are automatic, to about 0.3 m.
- A burst that ends before the point leaves the car rolling: `status.stop_at.to_go_m` says how much is left, so give
  `stop_at` again with the next plan. Less than 3 m before the point it goes on by itself until the car has stopped (2.5 s at most),
  so look at the way there before such a burst. Once the car has stood there for 1.5 s the burst ends (`reason: stopped_at`).
  Keep looking every 20 ticks on the way: `stop_at` sees no traffic.
- Do not count on a plan's end to stop you: most bursts end before the plan does, with the car still rolling.

<!-- /stop zones -->
## Checks worth running

```python
m.gap("V1")                                   # metres between your bodywork and V1, now
m.along([[5,0],[10,0.5],[15,1.5]])            # [(closest gap, id)] driving these waypoints, everything standing still
```

## The other modules (geometry and image processing only)

```python
from lib import camera, zoom, lanes
c = camera.load(frame_dir)["CAM_FRONT"]       # pixels of CAM_FRONT_full.jpg
c.ground_point(u, v)                          # (fwd, left) where a pixel meets a flat road, or None
c.to_pixel(fwd, left, up=0.0)                 # (u, v) of a point, or None if out of view
zoom.crop(frame_dir, "CAM_FRONT", (x0, y0, x1, y1), scale=4, brighten=2.5)     # pixels of _full.jpg; PNG path
zoom.around(frame_dir, "CAM_FRONT", fwd=25, left=-3.5, size_m=6)               # a box on the road
lanes.markings(frame_dir)                     # lane paint on CAM_FRONT: lines, centre_left, width. When
                                              # centre_left is None (night, glare, worn paint) ignore its lines
```

To place something the map is missing: read the pixel where it touches the road off the full-size
image, `ground_point` it, and `add` it. Flat-road geometry: good to ~25 m, worse beyond and on slopes.
