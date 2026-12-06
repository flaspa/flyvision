# Rock paper scissors dog

Show rock, paper or scissors to the Grove Vision AI V2 camera; the app recognises the gesture
and the Bittle answers: rock → `sit`, paper → `str` (stretch), scissors → `hi`, no hand →
it stands (`up`). The page says in big letters what the dog is doing. A move is made when the same gesture wins 2 of the last 3 frames, at most every 4 s, and not again while the same gesture is still shown. **STOP** lays the dog down and
pauses moves (press again to resume). The dog always rests on exit.

A toggle switches the classifier between the **fly brain** (a mushroom body: sparse random
expansion to 2,000 Kenyon cells, 5% active) and a **standard neural net** (MLP, backprop).
Both are trained at startup on all 240 photos of `~/Code/Drosophila/datasets/rps_grove_upright`
(the right-side-up copy of `rps_grove`; train + test, 16×16 RGB; `--train-on train` for the 160 training photos only), copied from `hackathon/rps_benchmark.py`. If `~/Code/Drosophila/datasets/rps_grove_session2` exists (photos in evening light), its photos
are added (`--extra DIR` for other folders). Benchmark on the 80 test photos, as the app sees them
(right side up, normalised), 40 photos per class: fly 71%, neural net 86%; training ~4 ms vs
~49 ms. Full results and what each step changed: [docs/benchmark.md](docs/benchmark.md) (with
the script that made them).

```sh
uv run rps-dog --mock --open                                   # recorded photos, simulated dog
uv run rps-dog --no-robot --open                               # camera and models only
uv run flybrain-bittle ble-run -- uv run rps-dog --ble Bittle61 --open
```

Several dogs can share the name Bittle61 (three did on 2026-12-05). Pin yours by address:
`uv run python -m camera_view.find_robot` (your dog, next to the computer, is the strongest
signal), then add `--address ADDR`. Flags: `--port PATH` (dog on USB), `--camera-port PATH`,
`--data DIR`, `--http-port N` (default 8797).

## Dog commands and the link

Under STOP, buttons send the firmware's postures and tricks by hand: stand, sit, rest, stretch,
say hi, pee, butt up, balance (no gaits: they walk). Gestures then wait 4 s, so the button's move
is seen. The line below says whether the dog answered the last command. "The dog answered" means
the Bluetooth board replied: it also does so when the battery is switched off and the servos do
not move, so if nothing moves, long-press the battery button first.

When the Bluetooth link drops (commands fail, or two in a row get no answer), the app reconnects
by itself, up to 3 tries, while the camera keeps running; the robot line turns red meanwhile.

## Lighting and orientation

- Every photo and live frame is normalised (each colour channel to mean 0, the photo to
  standard deviation 1), so a darker or differently lit room looks the same to the models.
  Held-out test with photos 40% darker: without it fly 39% / neural net 26%, with it 66% / 82%.
- The camera was turned upside down several times during capture (24 of 40 training photos
  per class one way, 16 the other). Every photo and live frame is turned to one orientation
  (wrist at the bottom) by matching the empty-scene photos; the page shows the camera that way
  up. Held-out test: fly 66% → 71%, neural net 82% → 86%. `rps_grove_upright` is the dataset
  with every photo right side up (originals untouched in `rps_grove`).
- Evening light (2026-12-05): with the room dark and the window blinds no longer bright, both
  models read the empty scene as rock or scissors and the dog fired at random. 12 empty-scene
  frames from the live stream, saved to `rps_grove_session2/train/none`, fixed it: on 6 held-out
  empty frames both models went from 0 of 6 to 6 of 6 "none". Add gestures in the new light with
  `uv run camera-view --capture --source grove --out ~/Code/Drosophila/datasets/rps_grove_session2`
  (stop rps-dog first: both use the camera).
