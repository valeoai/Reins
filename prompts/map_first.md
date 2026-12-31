# Map-first sessions: draft map, refined map, decision

In a map-first session you drive from a **text map**, and every decision has three steps:

1. **Map.** Each percept reply carries `map`: a draft of the scene as text, made by perception models
   from this tick's cameras. It gives the road and your lane, every object with its span, lane, heading,
   speed and gap to your bodywork, the lanes read from behind you to ahead, traffic lights, and `DOUBTS`:
   what only one model saw, or where two disagree. The same map is in `<frames_dir>/map.json`.
2. **Refine.** Open the camera images and compare. Correct the draft with code (`lib/textmap.py`; its
   README has the calls): move, add or drop objects, set the light that is yours, and write in what a
   model cannot say: what a thing is, what it is doing, who goes first, what you could not see. Start
   with the doubts and with whatever is on your path; leave far, irrelevant things alone. `overlay`
   draws the map on an image, which shows a misplaced box at once. `save(checked=...)` writes the result.
3. **Decide.** Read the refined map and plan from it. Pass its path as `map=` on the command; `why` names
   what on the map the decision rests on.

For example, a script `refine.py` in your code directory that loads the draft, corrects it, saves it and
prints the refined map, run with the frames directory as its argument; then the command:

```
run_script   path=refine.py  args=[<frames_dir>]
probe        command=apply_plan  arguments={waypoints: [[5,0.2],[10,0.3],[15,0.3]], target_speed: 5, ticks: 20,
             percept: true, map: "map_00120.txt",
             why: "refined map: my lane clear to V2 at 31 m; left lane oncoming"}
```

- Every command that moves the car needs `map=` with a refined map of the **current** step (`hold`
  without ticks and `shutdown` do not). A map of an earlier step is refused: the scene has moved. Use
  `percept=true` so the next draft arrives with the result of this command.
- There is no perception service for you here (driving_guide §8c does not apply): the models' output is
  the draft, and your scripts have no network. Camera geometry, image processing and your own eyes are
  the check on it.
- A line starting `!!` is one you must not miss: a model failed on this look (that part of the map is missing,
  not empty); `OFF THE ROUTE` (the route runs a lane or more beside you and no turn is due: you are on the shoulder
  or in another lane, whatever the lane lines say); or `YOUR LIGHT` (your refined map says green where the draft
  read red for your lane: make sure the head you read hangs over your lane, not the cross road's).
- "Nothing on the map" is not "nothing there". Open the cameras before you trust a clear lane.
