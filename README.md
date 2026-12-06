# flyvision: rock paper scissors with a robot dog, fly brain vs neural net

Built at *Fly Brain & Tiny Machines*, a BioCompute hackathon by Neuraffica (Berkeley, 2026-12-05).

Show rock, paper or scissors to the camera; the app recognises the gesture and a Petoi Bittle
robot dog answers: rock → sit, paper → stretch, scissors → wave hi. A toggle switches the
classifier between a **fly brain** (a model of the fruit fly's mushroom body: sparse expansion
to 2,000 Kenyon cells, each with 7 random inputs, top 5% active, one-pass learning with no
backpropagation) and a **standard neural net** (MLP trained with backpropagation).

## Results (80 held-out test photos, 4 classes, chance 25%)

| Model | Accuracy (40 photos per class) | Training time | Model size |
|---|---:|---:|---:|
| Fly mushroom body | 66% | ~6 ms | 86 KB |
| Standard neural net (MLP, backprop) | 89% | ~78 ms | 193 KB |

The fly model trains about 13× faster with half the memory and no backpropagation; the
standard neural net is more accurate. The fly model uses fly-like wiring statistics, not
measured FlyWire synapses. Full table and the script: [rps-dog/docs/benchmark.md](rps-dog/docs/benchmark.md).

## Running it

`rps-dog/` is a demo for Neuraffica's flybrain starter kit: it uses the kit's packages
(`flybrain-edge`, `flybrain-demo-api`, `camera-view`). Put the folder in the kit's `demos/`
and see [rps-dog/README.md](rps-dog/README.md). Hardware: Petoi Bittle X, Seeed Grove Vision
AI V2 camera (USB), a Mac with Bluetooth.

## Licence

Built on the flybrain starter kit, © 2026 Neuraffica, Inc., under the PolyForm Noncommercial
License 1.0.0 (see [LICENSE.md](LICENSE.md)).
