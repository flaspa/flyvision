# Rock-paper-scissors: fly mushroom body vs standard neural net

## Background subtraction (2026-12-05)

`docs/bgsub_eval.py` → `docs/bgsub.json`. The empty scene is subtracted from each photo
(normalised as in the app). Mean over 3 seeds; "new scene" = trained on daylight only, tested on
the evening photos with the evening background (as after pressing Resample background); "live
empty" = the 16 empty-scene frames that the models read as scissors, background from the first 8,
share of the last 8 read as "none".

| Model | Input | Daylight | Evening | New scene | Live empty → none |
|---|---|---|---|---|---|
| Fly brain (random wiring) | original | 77% | 77% | 39% | 0% |
| | **hand gate + original** | 77% | 77% | **62%** | **100%** |
| | photo − background | 77% | 77% | 25% | 100% |
| | photo + difference | 77% | 76% | 58% | 0% |
| Fly brain (FlyWire wiring) | original | 68% | 60% | 24% | 0% |
| | **hand gate + original** | 68% | 60% | **45%** | **100%** |
| Standard neural net | original | 79% | 83% | 32% | 100% |
| | **hand gate + original** | 79% | 83% | **46%** | **100%** |
| | photo − background | 79% | 70% | 25% | 100% |
| | photo + difference (closest background) | 78% | 86% | 48% | 100% |

Feeding the models photo − background loses accuracy: each session's photos were taken across
several slightly different scenes, so its background is blurred (empty photos differ from it by
0.23, live frames from a fresh background by 0.03). The hand gate (if the frame hardly differs
from the background, the answer is "none"; otherwise the unchanged model decides) never costs
accuracy and helps most where the scene is new. The app uses it, behind a toggle.

## Latest benchmark: the app's three models (2026-12-05)

The three models exactly as the app builds them (`rps_dog.models`, `rps_dog.connectome`), with
its per-photo normalisation and auto-orientation. Made by `app_benchmark.py` (raw numbers in
`app_benchmark.json`). Chance = 25%.

**Daylight, few photos.** N training photos per class drawn at random from
`rps_grove_upright/train` (10 draws; 1 draw at 40), scored on all 80 test photos. Mean ± std.

| Model | 1 | 3 | 5 | 10 | 40 photos per class | Training (40/class) | Decision per photo (batch of 80) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fly brain (random wiring, 6000 Kenyon cells, 16x16) | 47% ± 6% | 57% ± 6% | 66% ± 6% | 71% ± 4% | 76% | 23 ms | 51 µs |
| Fly brain (FlyWire wiring, 4750 Kenyon cells, 16x16) | 49% ± 8% | 60% ± 4% | 62% ± 4% | 65% ± 2% | 69% | 6 ms | 33 µs |
| Standard neural net (MLP, 32x32) | 49% ± 7% | 57% ± 5% | 62% ± 5% | 68% ± 6% | 82% | 119 ms | 1 µs |

**Evening light.** Trained on all 240 daylight photos plus the 160 evening training photos,
scored on the 80 evening test photos (`rps_grove_session2/test`); mean ± std over 3 seeds.

| Model | Accuracy | rock | paper | scissors | none |
|---|---:|---:|---:|---:|---:|
| Fly brain (random wiring, 6000 Kenyon cells, 16x16) | **77% ± 4%** | 42% | 95% | 72% | 100% |
| Fly brain (FlyWire wiring, 4750 Kenyon cells, 16x16) | **60% ± 7%** | 25% | 45% | 72% | 100% |
| Standard neural net (MLP, 32x32) | **83% ± 4%** | 83% | 80% | 75% | 93% |

- With few photos the fly brains keep up with or beat the neural net: at 5 per class the
  random-wiring fly brain scores 66% against 62%, at 10 per class 71% against 68%. The FlyWire
  wiring is level with the best at 1 and 3 photos per class (49%, 60%). Their learning is one
  pass with no backprop, and training takes milliseconds.
- With 40 photos per class and in the evening test the neural net is best (82% and
  83%), then the random-wiring fly brain (76%, 77%), then the FlyWire wiring (69%, 60%).
- The differences at 1 to 10 photos per class are within a few points and the spread over
  draws is 4 to 10 points, so treat them as level rather than as a ranking.

```sh
uv run python demos/rps-dog/docs/app_benchmark.py   # from flybrain/; FlyWire files needed
```

The sections below are the earlier measurements, kept for the record.

## Evening light: the app's models (2026-12-05)

A second session of 240 photos (`datasets/rps_grove_session2`, 160 train, 80 test) was taken in
the evening: room dark, window blinds no longer bright. Trained on the first session's 240
photos plus the 160 evening training photos, scored on the 80 evening test photos (never
trained on). Made by `evening_eval.py` with the app's own code (raw numbers in `evening.json`).

| Model | Trained on daylight photos only | + evening photos | rock | paper | scissors | none |
|---|---:|---:|---:|---:|---:|---:|
| Fly brain, first setup (16x16, 2000 Kenyon cells) | 30% | **71%** | 35% | 95% | 55% | 100% |
| Fly brain, the app (16x16, 6000 Kenyon cells, scaled readout) | 36% | **81%** | 65% | 95% | 65% | 100% |
| Standard neural net, first setup (16x16) | 26% | **55%** | 90% | 60% | 50% | 20% |
| Standard neural net, the app (32x32) | 46% | **82%** | 90% | 85% | 55% | 100% |

- Trained on daylight photos only, every setup scores 26% to 46% in the dark room (chance is
  25%): the empty scene was read as rock or scissors, and the dog moved at random.
- The fly brain's change: 6,000 Kenyon cells instead of 2,000, and each gesture's stored
  Kenyon-cell pattern scaled to the same length, so the gesture whose photos light up the most
  cells (paper) no longer wins by default. Rock: 35% -> 65%.
- The neural net's change: a 32x32 picture instead of 16x16. The empty scene: 20% -> 100%.

```sh
uv run python demos/rps-dog/docs/evening_eval.py   # from flybrain/
```

## FlyWire wiring: the fly brain with real synapses (2026-12-05)

The third toggle in the app. The projection neuron -> Kenyon cell synapses of both mushroom
bodies, from the FlyWire FAFB v783 release (classification, consolidated cell types,
connections_princeton): 296 projection neurons (`ALPN`), 4750 Kenyon cells
(`Kenyon_Cell`), 22298 connected pairs with at least 5 synapses (the FlyWire Codex
default), each Kenyon cell taking the synapse-weighted mean of its projection neurons. Each
side keeps its top 5% of Kenyon cells active (one APL neuron per side). Projection neurons of
the same glomerulus (cell type) share one input channel: 76 channels. The fly smells rather
than sees, so the step from the 768 image values to those channels is a fixed random mix: it
has no biological counterpart. Built from the files on this computer; no FlyWire data is in this
repository (`src/rps_dog/connectome.py`).

Mean ± std over 3 seeds. Daylight: 160 training photos, 80 test photos. Evening: 400 training
photos (all daylight + evening training), 80 evening test photos. Made by `connectome_eval.py`
(raw numbers in `connectome.json`).

| Model | Daylight | Evening |
|---|---:|---:|
| Fly brain, random wiring (6000 KCs, 7 random inputs each) | 77% ± 1% | 77% ± 4% |
| Fly brain, FlyWire wiring (both mushroom bodies) | 68% ± 1% | 60% ± 7% |
| Control: FlyWire wiring shuffled | 70% ± 4% | 60% ± 8% |
| Standard neural net (32x32) | 79% ± 3% | 83% ± 4% |

- The real wiring is less accurate than the random wiring on this task, mostly because every
  image has to pass through 76 glomerulus channels (the random wiring reads the pixels
  directly) and the real mushroom bodies have fewer Kenyon cells (4750 against 6,000).
- The shuffled control (same number of connections per cell, same synapse counts, joined at
  random) scores the same as the real wiring: for recognising these photos, which projection
  neuron connects to which Kenyon cell gives no measurable advantage.

```sh
uv run python demos/rps-dog/docs/connectome_eval.py   # from flybrain/; needs the FAFB v783 files
```

## Daylight: the first benchmark, model setups as first copied

Data: `datasets/rps_grove_upright` (the 240 photos of `rps_grove`, all turned right side up;
160 train, 80 test; 4 classes: rock, paper, scissors, none). Chance = 25%. Run 2026-12-05.
Accuracy on all 80 test photos (never trained on); mean ± std over 10 random draws of the
training photos (1 draw at 40 per class). Times on this laptop.

### Right side up, per-photo normalisation

| Model | Photos per class | Test accuracy | Training time | Model size |
|---|---:|---:|---:|---:|
| Fly mushroom body | 1 | 50% ± 6% | 0.4 ms | 86 KB |
| Fly mushroom body | 3 | 57% ± 6% | 0.4 ms | 86 KB |
| Fly mushroom body | 5 | 64% ± 5% | 0.6 ms | 86 KB |
| Fly mushroom body | 10 | 70% ± 6% | 0.9 ms | 86 KB |
| Fly mushroom body | 40 | 71% ± 0% | 3.5 ms | 86 KB |
| Control: no fly sparsity (dense, 50% active) | 1 | 53% ± 8% | 0.3 ms | 6031 KB |
| Control: no fly sparsity (dense, 50% active) | 3 | 59% ± 6% | 0.5 ms | 6031 KB |
| Control: no fly sparsity (dense, 50% active) | 5 | 61% ± 6% | 0.7 ms | 6031 KB |
| Control: no fly sparsity (dense, 50% active) | 10 | 67% ± 4% | 1.2 ms | 6031 KB |
| Control: no fly sparsity (dense, 50% active) | 40 | 68% ± 0% | 4.4 ms | 6031 KB |
| Standard neural net (MLP, backprop) | 1 | 48% ± 7% | 32.5 ms | 193 KB |
| Standard neural net (MLP, backprop) | 3 | 60% ± 7% | 34.9 ms | 193 KB |
| Standard neural net (MLP, backprop) | 5 | 66% ± 5% | 34.9 ms | 193 KB |
| Standard neural net (MLP, backprop) | 10 | 74% ± 4% | 37.1 ms | 193 KB |
| Standard neural net (MLP, backprop) | 40 | 86% ± 0% | 48.5 ms | 193 KB |
| Nearest neighbour (pixels) | 1 | 52% ± 4% | 0.0 ms | 3 KB |
| Nearest neighbour (pixels) | 3 | 64% ± 8% | 0.0 ms | 9 KB |
| Nearest neighbour (pixels) | 5 | 70% ± 5% | 0.0 ms | 15 KB |
| Nearest neighbour (pixels) | 10 | 73% ± 6% | 0.0 ms | 30 KB |
| Nearest neighbour (pixels) | 40 | 76% ± 0% | 0.0 ms | 120 KB |

### What each step changed (40 photos per class)

| Model | Original photos, raw (first benchmark) | Right side up | Right side up + normalisation (the app) |
|---|---:|---:|---:|
| Fly mushroom body | 66% | 68% | 71% |
| Control: no fly sparsity (dense, 50% active) | 62% | 71% | 68% |
| Standard neural net (MLP, backprop) | 89% | 88% | 86% |
| Nearest neighbour (pixels) | 81% | 74% | 76% |

- Turning every photo right side up helps most with few photos: the fly mushroom body at 5
  per class goes from 49% to 59%, the neural net from 65% to 70%.
- Normalisation adds a little more for the fly brain (71% at 40 per class) and costs the
  neural net about 1 point here, where test photos have the same light as training. Its
  point is other light: test photos made 40% darker dropped to 39% (fly) and 26% (neural
  net) without it, against 66% and 82% with it (measured once, before the
  orientation fix; not part of this script).
- The app trains on all 240 photos (train + test), plus `datasets/rps_grove_session2` if it
  exists (photos in evening light), so this table does not measure live accuracy.

Reproduce (from `flybrain/`; raw numbers for all three runs in `benchmark.json`):

```sh
uv run python demos/rps-dog/docs/rps_benchmark.py --data ~/Code/Drosophila/datasets/rps_grove_upright --normalize   # the app
uv run python demos/rps-dog/docs/rps_benchmark.py --data ~/Code/Drosophila/datasets/rps_grove_upright               # right side up
uv run python demos/rps-dog/docs/rps_benchmark.py --data ~/Code/Drosophila/datasets/rps_grove                       # original
```

The script was copied 2026-12-05 from `hackathon/rps_benchmark/` (`--normalize` added).
