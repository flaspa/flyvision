# Rock-paper-scissors: fly mushroom body vs standard neural net

Data: `datasets/rps_grove_upright` (the 240 photos of `rps_grove`, all turned right side up;
160 train, 80 test; 4 classes: rock, paper, scissors, none). Chance = 25%. Run 2026-12-05.
Accuracy on all 80 test photos (never trained on); mean ± std over 10 random draws of the
training photos (1 draw at 40 per class). Times on this laptop.

## As the app sees the photos: right side up, per-photo normalisation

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

## What each step changed (40 photos per class)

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
