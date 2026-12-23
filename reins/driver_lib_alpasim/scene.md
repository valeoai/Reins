## scene: FlexFuser perception (road ahead)

```python
from lib import scene
s = scene.read(frame_dir)                      # ~1 s
print(scene.describe(s))
s["objects"]      # nearest first: class, fwd/left (centre), near_fwd/near_left (nearest point),
                  # yaw_rel_deg (+ = turned left, ~180 = oncoming), length_m, width_m, speed_mps, score
s["lanes"]        # centre_left and heading_deg of your lane, and every lane centreline in "lines"
scene.is_road(s, fwd, left)                   # True where the map says road
png = scene.render(s)                         # bird's-eye picture: forward up, you at the bottom
```

FlexFuser is a driving network trained on real drives with this kind of front camera; here only its
perception is used: boxes for vehicles, walkers, bikers and obstacles (signs, cones, barriers), and a
bird's-eye map of road, walkways and lane centrelines, at 0.25 m. It looks AHEAD only (0 to 62 m, 32 m
each side): for what is beside or behind you, use `objects.scan` and the side and back cameras. It
reports no traffic lights and no lane markings: use `lights.scan()` (below) and
`lanes.markings()`. `lanes.LaneTracker` works on `s["lanes"]` using its `centre_left` and
`heading_deg` (`width` is always `None` here; do not pass `s["lanes"]` to `lanes.describe()`, use
`scene.describe(s)` instead).

## lights: traffic lights ahead

```python
from lib import lights
found = lights.scan(frame_dir)                 # ~2 s
print(lights.describe(found))                  # state, distance, side and height of each
png = lights.sheet(frame_dir, found)           # up to 12 nearest lights enlarged, numbered the same: read it
```

SAM 3 finds the lights in two sharp front views (a 28 degree telephoto and a 90 degree view tilted up),
Depth Pro 2 places them, and the colour is read from the lit lamp. It does not know which light is
yours: pedestrian, tram and cross-street lights come back too. `unknown` is usually a light seen from
behind or the side. Run it when you approach a junction and before you pass one; look at the sheet
before you act on a colour, above all when it says `tiny`.

Checked by eye on rendered frames of four scenes. By day, on two scenes it was not tuned on, 39 of the
41 colours it named were right, out to about 150 m (the two errors were false ambers; one is since fixed).
No lit amber has been tested. At night (one scene, the one it was tuned on) it found the signals ahead
with the right colour, but also named a neon sign and two tail lights. The reconstruction can fade a
light between two colours for a second or two: `unknown` then, so look again before you go.

## Accuracy on these scenes

The images are of a real road, reconstructed. The accuracy figures above for `objects` and `lanes` were
measured in CARLA: expect worse here.
