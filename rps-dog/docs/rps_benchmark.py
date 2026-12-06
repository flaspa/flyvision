"""Rock-paper-scissors benchmark: fly mushroom body vs a standard neural net, few examples.

Every model sees the same photos: N training photos per class (N = 1, 3, 5, 10, 40, drawn at
random from train/, repeated over several draws) and is scored on all of test/ (never trained
on). numpy + Pillow only.

    uv run python demos/rps-dog/docs/rps_benchmark.py [--data datasets/rps_grove] [--normalize]

--normalize applies the rps-dog app's per-photo normalisation (each colour channel to mean 0,
then the photo to standard deviation 1), so a darker or bluer room looks the same. Point --data
at datasets/rps_grove_upright for the photos as the app sees them (all right side up).

Models
- Fly mushroom body: 2,000 Kenyon cells, each wired to 7 random inputs (PN->KC claws; ~7 is
  the typical count reported for the fly), only the top 5% stay active (APL inhibition), one
  learned layer: each class stores the Kenyon cells its examples activated (one-shot,
  no backprop). Random wiring with fly statistics, not measured FlyWire synapses.
- Control, no fly sparsity: same expansion but dense wiring and 50% active.
- Standard neural net: MLP (768 -> 64 ReLU -> 4) trained by backprop (Adam, 300 epochs).
- Nearest neighbour on pixels: stores every training photo.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["rock", "paper", "scissors", "none"]
SIDE = 16  # images reduced to 16x16 RGB = 768 inputs, the same for every model
NS = [1, 3, 5, 10, 40]
DRAWS = 10
NORMALIZE = False  # --normalize


def norm_img(x):
    """As rps_dog.models.norm_img: channel means to 0, then the photo to std 1."""
    if not NORMALIZE:
        return x
    c = x.reshape(-1, 3)
    c = c - c.mean(0)
    return (c / (c.std() + 1e-3)).ravel()


def load(split_dir: Path):
    X, y = [], []
    for ci, c in enumerate(CLASSES):
        for f in sorted((split_dir / c).glob("*.jpg")):
            with Image.open(f) as im:
                small = im.convert("RGB").resize((SIDE, SIDE), Image.BILINEAR)
            X.append(norm_img(np.asarray(small, dtype=np.float32).ravel() / 255))
            y.append(ci)
    return np.array(X), np.array(y)


class MushroomBody:
    def __init__(self, n_in, n_kc=2000, claws=7, active=0.05, seed=0):
        rng = np.random.default_rng(seed)
        self.W = np.zeros((n_in, n_kc), dtype=np.float32)
        if claws is None:  # dense control
            self.W = rng.random((n_in, n_kc), dtype=np.float32)
        else:
            for k in range(n_kc):
                self.W[rng.choice(n_in, claws, replace=False), k] = 1.0
        self.k_active = max(1, int(round(active * n_kc)))

    def code(self, X):
        Z = (X - self.mu) / self.sd  # input normalisation (like antennal-lobe gain control)
        A = Z @ self.W
        idx = np.argpartition(-A, self.k_active - 1, axis=1)[:, : self.k_active]
        K = np.zeros_like(A, dtype=bool)
        np.put_along_axis(K, idx, True, axis=1)
        return K

    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 0.05
        K = self.code(X)
        self.M = np.stack([K[y == c].mean(0) for c in range(len(CLASSES))])  # KC->output weights
        return self

    def predict(self, X):
        return (self.code(X).astype(np.float32) @ self.M.T).argmax(1)


class MLP:
    def __init__(self, n_in, hidden=64, epochs=300, lr=0.01, wd=1e-3, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2 / n_in), (n_in, hidden)).astype(np.float32)
        self.b1 = np.zeros(hidden, np.float32)
        self.W2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, len(CLASSES))).astype(np.float32)
        self.b2 = np.zeros(len(CLASSES), np.float32)
        self.epochs, self.lr, self.wd = epochs, lr, wd

    def _fwd(self, X):
        H = np.maximum(0, X @ self.W1 + self.b1)
        L = H @ self.W2 + self.b2
        P = np.exp(L - L.max(1, keepdims=True))
        return H, P / P.sum(1, keepdims=True)

    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 0.05
        X = (X - self.mu) / self.sd
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        Y = np.eye(len(CLASSES), dtype=np.float32)[y]
        for t in range(1, self.epochs + 1):
            H, P = self._fwd(X)
            dL = (P - Y) / len(X)
            gW2 = H.T @ dL + self.wd * self.W2
            dH = (dL @ self.W2.T) * (H > 0)
            grads = [X.T @ dH + self.wd * self.W1, dH.sum(0), gW2, dL.sum(0)]
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                p -= self.lr * (m[i] / (1 - 0.9**t)) / (np.sqrt(v[i] / (1 - 0.999**t)) + 1e-8)
        return self

    def predict(self, X):
        return self._fwd((X - self.mu) / self.sd)[1].argmax(1)


class NearestNeighbour:
    def fit(self, X, y):
        self.X, self.y = X, y
        return self

    def predict(self, X):
        d = ((X[:, None, :] - self.X[None, :, :]) ** 2).sum(2)
        return self.y[d.argmin(1)]


MODELS = {
    "Fly mushroom body": lambda n_in, s: MushroomBody(n_in, seed=s),
    "Control: no fly sparsity (dense, 50% active)": lambda n_in, s: MushroomBody(
        n_in, claws=None, active=0.5, seed=s
    ),
    "Standard neural net (MLP, backprop)": lambda n_in, s: MLP(n_in, seed=s),
    "Nearest neighbour (pixels)": lambda n_in, s: NearestNeighbour(),
}


def size_kb(model, n_train):
    if isinstance(model, MushroomBody):  # sparse wiring as indices + output weights
        wiring = (
            7 * model.W.shape[1]
            if model.W.max() == 1 and model.W.sum() < model.W.size
            else model.W.size
        )
        return (wiring + model.M.size) * 4 / 1024
    if isinstance(model, MLP):
        return sum(p.size for p in (model.W1, model.b1, model.W2, model.b2)) * 4 / 1024
    return n_train * SIDE * SIDE * 3 / 1024  # stored photos, 1 byte per value


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--data", default=str(root / "datasets/rps_grove"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "rps_benchmark"))
    ap.add_argument("--normalize", action="store_true", help="per-photo normalisation (as the app)")
    a = ap.parse_args()
    global NORMALIZE
    NORMALIZE = a.normalize
    data = Path(a.data)
    Xtr, ytr = load(data / "train")
    Xte, yte = load(data / "test")
    print(f"train {len(Xtr)} photos, test {len(Xte)} photos, from {data}")
    results = []
    for name, make in MODELS.items():
        for n in NS:
            accs, t_fit, t_pred, kb = [], [], [], 0.0
            draws = 1 if n == 40 else DRAWS
            for s in range(draws):
                rng = np.random.default_rng(1000 + s)
                idx = np.concatenate(
                    [rng.choice(np.flatnonzero(ytr == c), n, replace=False) for c in range(4)]
                )
                model = make(Xtr.shape[1], s)
                t0 = time.perf_counter()
                model.fit(Xtr[idx], ytr[idx])
                t1 = time.perf_counter()
                pred = model.predict(Xte)
                t2 = time.perf_counter()
                accs.append((pred == yte).mean())
                t_fit.append(t1 - t0)
                t_pred.append((t2 - t1) / len(Xte))
                kb = size_kb(model, len(idx))
            results.append(
                dict(
                    model=name,
                    n_per_class=n,
                    acc_mean=float(np.mean(accs)),
                    acc_std=float(np.std(accs)),
                    draws=draws,
                    train_ms=1000 * float(np.mean(t_fit)),
                    predict_ms=1000 * float(np.mean(t_pred)),
                    size_kb=float(kb),
                )
            )
            print(
                f"  {name:46s} n={n:2d}  acc {np.mean(accs):5.1%} ± {np.std(accs):4.1%}"
                f"  train {1000 * np.mean(t_fit):7.1f} ms"
            )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    lines = [
        "# Rock-paper-scissors: fly mushroom body vs standard neural net",
        "",
        f"Data: `datasets/{data.name}` ({len(Xtr)} train, {len(Xte)} test photos, 4 classes: "
        + ", ".join(CLASSES)
        + "). Chance = 25%.",
        f"Accuracy on all {len(Xte)} test photos; mean ± std over {DRAWS} random draws of the "
        "training photos (1 draw at 40 per class). Times on this laptop.",
        "Preprocessing: 16x16 RGB"
        + (", per-photo normalisation (as the app)." if NORMALIZE else ", no normalisation."),
        "",
        "| Model | Photos per class | Test accuracy | Training time | Model size |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['model']} | {r['n_per_class']} | {r['acc_mean']:.0%} ± {r['acc_std']:.0%} "
            f"| {r['train_ms']:.1f} ms | {r['size_kb']:.0f} KB |"
        )
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {out / 'results.md'}")


if __name__ == "__main__":
    main()
