"""The latest benchmark: the app's three models, exactly as the app builds them.

Daylight (rps_grove_upright, all right side up): N training photos per class (N = 1, 3, 5, 10,
40, drawn at random from train/, 10 draws; 1 draw at 40), scored on all 80 test photos.
Evening: trained on all 240 daylight photos plus the 160 evening training photos
(rps_grove_session2/train), scored on the 80 evening test photos; 3 seeds.
Per-photo normalisation and auto-orientation as in the app (rps_dog.models).

    uv run python demos/rps-dog/docs/app_benchmark.py [--datasets DIR] [--fafb DIR]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from rps_dog import connectome as C
from rps_dog import models as m

NS = (1, 3, 5, 10, 40)
DRAWS = 10
EVENING_SEEDS = (0, 1, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--datasets", type=Path, default=Path("~/Code/Drosophila/datasets").expanduser()
    )
    ap.add_argument("--fafb", type=Path, default=C.FAFB)
    ap.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent / "app_benchmark.json"
    )
    a = ap.parse_args()
    day, eve = a.datasets / "rps_grove_upright", a.datasets / "rps_grove_session2"
    wiring = C.load_wiring(a.fafb)
    m.fit_orientation(day)
    models = {  # as SETUP in rps_dog.cli
        "Fly brain (random wiring, 6000 Kenyon cells, 16x16)": (
            16,
            lambda n, s: m.MushroomBody(n, n_kc=6000, unit=True, seed=s),
        ),
        "Fly brain (FlyWire wiring, 4750 Kenyon cells, 16x16)": (
            16,
            lambda n, s: C.FlyConnectome(n, wiring, seed=s),
        ),
        "Standard neural net (MLP, 32x32)": (32, lambda n, s: m.MLP(n, seed=s)),
    }
    data = {}
    for side in {s for s, _ in models.values()}:
        d = [m.load(day / s, side) for s in ("train", "test")]
        e = [m.load(eve / s, side) for s in ("train", "test")]
        data[side] = (d, e)
    rows = []
    for name, (side, make) in models.items():
        (Xtr, ytr), (Xte, yte) = data[side][0]
        row = {"model": name, "daylight": {}, "evening": {}}
        for n in NS:
            accs, t_fit, t_pred = [], [], []
            for s in range(1 if n == 40 else DRAWS):
                rng = np.random.default_rng(1000 + s)
                idx = np.concatenate(
                    [rng.choice(np.flatnonzero(ytr == c), n, replace=False) for c in range(4)]
                )
                t0 = time.perf_counter()
                model = make(Xtr.shape[1], s).fit(Xtr[idx], ytr[idx])
                t1 = time.perf_counter()
                pred = model.predict(Xte)
                t2 = time.perf_counter()
                accs.append(float((pred == yte).mean()))
                t_fit.append(t1 - t0)
                t_pred.append((t2 - t1) / len(Xte))
            row["daylight"][n] = {
                "mean": float(np.mean(accs)),
                "std": float(np.std(accs)),
                "train_ms": 1000 * float(np.mean(t_fit)),
                "decide_ms": 1000 * float(np.mean(t_pred)),
            }
        d, e = data[side]
        X = np.concatenate([d[0][0], d[1][0], e[0][0]])
        y = np.concatenate([d[0][1], d[1][1], e[0][1]])
        accs, per = [], []
        for s in EVENING_SEEDS:
            p = make(X.shape[1], s).fit(X, y).predict(e[1][0])
            accs.append(float((p == e[1][1]).mean()))
            per.append([float((p[e[1][1] == k] == k).mean()) for k in range(4)])
        row["evening"] = {
            "mean": float(np.mean(accs)),
            "std": float(np.std(accs)),
            "per_class": dict(zip(m.CLASSES, np.mean(per, 0).tolist(), strict=True)),
        }
        rows.append(row)
        curve = "  ".join(f"{n}:{row['daylight'][n]['mean']:.0%}" for n in NS)
        print(
            f"{name:54s} daylight {curve} | evening {row['evening']['mean']:.0%} "
            f"± {row['evening']['std']:.0%}"
        )
    a.out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
