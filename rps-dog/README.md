# Rock paper scissors dog

Show rock, paper or scissors to the Grove Vision AI V2 camera; the app recognises the gesture
and the Bittle answers: rock → `sit`, paper → `str` (stretch), scissors → `hi`, no hand →
it stands (`up`). The page says in big letters what the dog is doing. A move is made when the same gesture is wins 2 of the last 3 frames, at most every 4 s, and not again while the same gesture is still shown. **STOP** lays the dog down and
pauses moves (press again to resume). The dog always rests on exit.

A toggle switches the classifier between the **fly brain** (a mushroom body: sparse random
expansion to 2,000 Kenyon cells, 5% active) and a **standard neural net** (MLP, backprop).
Both are trained at startup on all 240 photos of `~/Code/Drosophila/datasets/rps_grove_upright`
(the right-side-up copy of `rps_grove`; train + test, 16×16 RGB; `--train-on train` for the 160 training photos only), copied from `hackathon/rps_benchmark.py`. Benchmark on the 80 test photos:
fly 66%, neural net 89%; training ~6 ms vs ~78 ms. Full results:
[docs/benchmark.md](docs/benchmark.md) (with the script that made them).

```sh
uv run rps-dog --mock --open                                   # recorded photos, simulated dog
uv run rps-dog --no-robot --open                               # camera and models only
uv run flybrain-bittle ble-run -- uv run rps-dog --ble Bittle61 --open
```

Several dogs can share the name Bittle61 (three did on 2026-12-05). Pin yours by address:
`uv run python -m camera_view.find_robot` (your dog, next to the computer, is the strongest
signal), then add `--address ADDR`. Flags: `--port PATH` (dog on USB), `--camera-port PATH`,
`--data DIR`, `--http-port N` (default 8797).

## Lighting and orientation

- Every photo and live frame is normalised (each colour channel to mean 0, the photo to
  standard deviation 1), so a darker or differently lit room looks the same to the models.
  Held-out test with photos 40% darker: without it fly 39% / neural net 26%, with it 66% / 82%.
- The camera was turned upside down several times during capture (24 of 40 training photos
  per class one way, 16 the other). Every photo and live frame is turned to one orientation
  (wrist at the bottom) by matching the empty-scene photos; the page shows the camera that way
  up. Held-out test: fly 66% → 71%, neural net 82% → 86%. `rps_grove_upright` is the dataset
  with every photo right side up (originals untouched in `rps_grove`).
