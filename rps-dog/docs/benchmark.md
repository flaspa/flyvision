# Rock-paper-scissors: fly mushroom body vs standard neural net

Data: `datasets/rps_grove` (160 train, 80 test photos, 4 classes: rock, paper, scissors, none). Chance = 25%.
Accuracy on all 80 test photos; mean ± std over 10 random draws of the training photos (1 draw at 40 per class). Times on this laptop.

| Model | Photos per class | Test accuracy | Training time | Model size |
|---|---:|---:|---:|---:|
| Fly mushroom body | 1 | 33% ± 7% | 0.7 ms | 86 KB |
| Fly mushroom body | 3 | 41% ± 9% | 0.8 ms | 86 KB |
| Fly mushroom body | 5 | 49% ± 6% | 1.2 ms | 86 KB |
| Fly mushroom body | 10 | 57% ± 7% | 1.8 ms | 86 KB |
| Fly mushroom body | 40 | 66% ± 0% | 6.0 ms | 86 KB |
| Control: no fly sparsity (dense, 50% active) | 1 | 38% ± 6% | 0.4 ms | 6031 KB |
| Control: no fly sparsity (dense, 50% active) | 3 | 46% ± 7% | 0.8 ms | 6031 KB |
| Control: no fly sparsity (dense, 50% active) | 5 | 51% ± 5% | 1.4 ms | 6031 KB |
| Control: no fly sparsity (dense, 50% active) | 10 | 53% ± 4% | 2.3 ms | 6031 KB |
| Control: no fly sparsity (dense, 50% active) | 40 | 62% ± 0% | 7.3 ms | 6031 KB |
| Standard neural net (MLP, backprop) | 1 | 38% ± 8% | 56.6 ms | 193 KB |
| Standard neural net (MLP, backprop) | 3 | 54% ± 8% | 57.9 ms | 193 KB |
| Standard neural net (MLP, backprop) | 5 | 65% ± 5% | 57.9 ms | 193 KB |
| Standard neural net (MLP, backprop) | 10 | 74% ± 4% | 59.7 ms | 193 KB |
| Standard neural net (MLP, backprop) | 40 | 89% ± 0% | 78.0 ms | 193 KB |
| Nearest neighbour (pixels) | 1 | 39% ± 7% | 0.0 ms | 3 KB |
| Nearest neighbour (pixels) | 3 | 57% ± 8% | 0.0 ms | 9 KB |
| Nearest neighbour (pixels) | 5 | 65% ± 6% | 0.0 ms | 15 KB |
| Nearest neighbour (pixels) | 10 | 73% ± 4% | 0.0 ms | 30 KB |
| Nearest neighbour (pixels) | 40 | 81% ± 0% | 0.0 ms | 120 KB |


Copied 2026-12-05 from `hackathon/rps_benchmark/`. Reproduce with `uv run python demos/rps-dog/docs/rps_benchmark.py` (the script in this folder; raw numbers in `benchmark.json`).
