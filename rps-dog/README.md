# Rock paper scissors dog

Show rock, paper or scissors to the Grove Vision AI V2 camera; the app recognises the gesture
and the Bittle answers: rock → `sit`, paper → `str` (stretch), scissors → `hi`, no hand →
it stands (`up`). The page says in big letters what the dog is doing. A move is made when the last N recognised poses are all the same gesture (N: the slider on
the page, 3 to 10, default 3; about 0.4 to 1.2 s at 8 frames a second), at once (no pause after the last move), and not
again while the same gesture is still shown. A trick cannot be interrupted: the firmware reads
the next command only when "hi" (about 4.7 s) has finished; sit, stretch and stand take under
1 s. While the dog is busy, only the newest gesture is kept, shown as "next" on the page, and
done the moment the dog has finished (gestures shown in between are skipped). **STOP** lays the dog down and
pauses moves (press again to resume). The dog always rests on exit.

A toggle switches the classifier between the **fly brain** (a mushroom body: sparse random
expansion to 6,000 Kenyon cells, 5% active, one-shot learning, each gesture's stored pattern
scaled to the same length; 16×16 RGB input) and a **standard neural net** (MLP, backprop;
32×32 RGB input). Both are trained at startup on all 240 photos of
`~/Code/Drosophila/datasets/rps_grove_upright` (the right-side-up copy of `rps_grove`; train +
test; `--train-on train` for the 160 training photos only), plus the photos of
`~/Code/Drosophila/datasets/rps_grove_session2` if it exists (240 photos in evening light;
`--extra DIR` for other folders). The models were copied from `hackathon/rps_benchmark.py`.

Latest benchmark (`docs/app_benchmark.py`, the three models as the app builds them):

| Model | 5 photos/class | 40 photos/class | Evening light |
|---|---:|---:|---:|
| Fly brain (random wiring) | 66% | 76% | 77% |
| Fly brain (FlyWire wiring) | 62% | 69% | 60% |
| Standard neural net | 62% | 82% | 83% |

With few photos the fly brains keep up with the neural net; with many photos it is best.
Details and earlier measurements: [docs/benchmark.md](docs/benchmark.md), with the scripts
that made the numbers.

A third toggle, **Fly brain (FlyWire wiring)**, uses the real projection neuron -> Kenyon cell
synapses of both mushroom bodies from FlyWire FAFB v783 (296 projection neurons, 4750
Kenyon cells, 22298 connections). It is built at startup from the release files in
`~/Code/Drosophila/datasets/FAFB_v783` (`--fafb DIR`; download them from the FlyWire Codex) and
cached in `~/.cache/rps-dog/`; without them the toggle is hidden. It is less accurate than the
random wiring here, and a shuffled copy of it scores the same (daylight 68% vs 70%, evening 60%
vs 60%): see [docs/benchmark.md](docs/benchmark.md).

The slider and the model toggle are remembered between runs in `~/.config/rps-dog/settings.json`.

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

The dog is optional: the demo runs the same with or without it. Without it (switched off, flat
battery, out of range) the page says "The dog would be ..." and the app tries to reach it again
every 30 s; when it comes on, it is used from then on. When the Bluetooth link drops (commands
fail, or two in a row get no answer), the app reconnects the same way while the camera keeps
running; the robot line is red meanwhile.

## The background matters: background subtraction

The models compare whole pictures, background included, so a new background or new light (a
different room, the dog in view or not, lamps on) can look like a gesture: on 2026-12-05 an
empty scene read as scissors. Two things on the page deal with it:

- **Background subtraction** (toggle, off by default; remembered): the app keeps a picture of the
  empty scene and compares every frame with it (mean difference, shown on the page). Below 0.12
  (`--gate-threshold`) no hand is in view and the answer is "none" without asking the model;
  above it the model decides as before. While the scene is empty and still, the background
  follows it slowly (light changing); while a hand is in view it is kept. If the picture stays
  still but different for 10 s, the page asks for a resample. The background is taken from the
  first 2 s after start. Measured: never less accurate, and in a scene the models never saw
  fly 39% → 62%, neural net 32% → 46%; the empty frames that read as scissors became "none"
  ([docs/benchmark.md](docs/benchmark.md)).
- **Resample background** (no hand in view): takes the next 16 frames as the background, saves
  them as received to `~/Code/Drosophila/datasets/rps_grove_live/train/none` and retrains all
  models with them (under a second). Press it whenever the scene changes. Delete that folder to
  forget the photos.

Keep the dog out of the camera's view: when it moves, the scene changes and looks like a hand.

## Lighting and orientation

- Every photo and live frame is normalised (each colour channel to mean 0, the photo to
  standard deviation 1), so a darker or differently lit room looks the same to the models.
  Held-out test with photos 40% darker: without it fly 39% / neural net 26%, with it 66% / 82%.
- The camera was turned upside down several times during capture (24 of 40 training photos
  per class one way, 16 the other). Every photo and live frame is turned to one orientation
  (wrist at the bottom) by matching the empty-scene photos. Held-out test: fly 66% → 71%, neural
  net 82% → 86%. `rps_grove_upright` is the dataset with every photo right side up (originals
  untouched in `rps_grove`). With it (the default), live frames are used as the camera sends
  them, in one fixed orientation: guessing it frame by frame flipped the picture whenever the
  scene changed. If the camera is mounted the other way up, pass `--rotate 180`.
- Evening light (2026-12-05): with the room dark and the window blinds no longer bright, both
  models read the empty scene as rock or scissors and the dog fired at random. 12 empty-scene
  frames from the live stream, saved to `rps_grove_session2/train/none`, fixed it: on 6 held-out
  empty frames both models went from 0 of 6 to 6 of 6 "none". Add gestures in the new light with
  `uv run camera-view --capture --source grove --out ~/Code/Drosophila/datasets/rps_grove_session2`
  (stop rps-dog first: both use the camera).
