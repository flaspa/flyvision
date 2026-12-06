"""Evening light: how the app's models do on held-out photos taken in a darker room.

Trains on the first session (all 240 photos of rps_grove_upright, daylight) plus the training
photos of the second session (rps_grove_session2/train, 160 photos, evening light) and scores
on rps_grove_session2/test (80 photos, never trained on). Uses the app's own code
(rps_dog.models: orientation, normalisation, models), so it measures what the app does.

    uv run python demos/rps-dog/docs/evening_eval.py [--datasets ~/Code/Drosophila/datasets]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from rps_dog import models as m

SETUPS = {
    "Fly brain, first setup (16x16, 2000 Kenyon cells)": (16, lambda n: m.MushroomBody(n)),
    "Fly brain, the app (16x16, 6000 Kenyon cells, scaled readout)": (
        16,
        lambda n: m.MushroomBody(n, n_kc=6000, unit=True),
    ),
    "Standard neural net, first setup (16x16)": (16, lambda n: m.MLP(n)),
    "Standard neural net, the app (32x32)": (32, lambda n: m.MLP(n)),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--datasets", type=Path, default=Path("~/Code/Drosophila/datasets").expanduser()
    )
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "evening.json")
    a = ap.parse_args()
    day, eve = a.datasets / "rps_grove_upright", a.datasets / "rps_grove_session2"
    m.fit_orientation(day)
    rows = []
    for name, (side, make) in SETUPS.items():
        parts = [
            m.load(day / "train", side),
            m.load(day / "test", side),
            m.load(eve / "train", side),
        ]
        X = np.concatenate([p[0] for p in parts])
        y = np.concatenate([p[1] for p in parts])
        Xt, yt = m.load(eve / "test", side)
        before = [m.load(day / "train", side), m.load(day / "test", side)]  # daylight only
        Xd = np.concatenate([p[0] for p in before])
        yd = np.concatenate([p[1] for p in before])
        t = time.perf_counter()
        model = make(X.shape[1]).fit(X, y)
        train_ms = (time.perf_counter() - t) * 1000
        p = model.predict(Xt)
        pd = make(Xd.shape[1]).fit(Xd, yd).predict(Xt)
        row = {
            "setup": name,
            "daylight_only": float((pd == yt).mean()),
            "with_evening": float((p == yt).mean()),
            "per_class": {c: float((p[yt == k] == k).mean()) for k, c in enumerate(m.CLASSES)},
            "train_ms": train_ms,
            "photos": len(X),
        }
        rows.append(row)
        per = " ".join(f"{c} {v:.0%}" for c, v in row["per_class"].items())
        print(
            f"{name:64s} daylight only {row['daylight_only']:4.0%} | with evening photos "
            f"{row['with_evening']:4.0%} [{per}]  train {train_ms:.0f} ms"
        )
    a.out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
