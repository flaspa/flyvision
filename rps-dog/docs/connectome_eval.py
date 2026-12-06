"""Does the real FlyWire wiring help? The app's three models, plus a shuffled-wiring control.

Daylight: trained on the 160 training photos of rps_grove_upright, scored on its 80 test photos.
Evening: trained on all 240 daylight photos plus the 160 evening training photos
(rps_grove_session2/train), scored on the 80 evening test photos. Mean ± std over 3 seeds
(the random parts: pixel-to-glomerulus mix, random wiring, shuffles). Uses the app's own code.

    uv run python demos/rps-dog/docs/connectome_eval.py [--datasets DIR] [--fafb DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from rps_dog import connectome as C
from rps_dog import models as m

SEEDS = (0, 1, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--datasets", type=Path, default=Path("~/Code/Drosophila/datasets").expanduser()
    )
    ap.add_argument("--fafb", type=Path, default=C.FAFB)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "connectome.json")
    a = ap.parse_args()
    day, eve = a.datasets / "rps_grove_upright", a.datasets / "rps_grove_session2"
    wiring = C.load_wiring(a.fafb)
    m.fit_orientation(day)

    def sets(side):
        d = [m.load(day / s, side) for s in ("train", "test")]
        e = [m.load(eve / s, side) for s in ("train", "test")]
        evening_X = np.concatenate([d[0][0], d[1][0], e[0][0]])
        evening_y = np.concatenate([d[0][1], d[1][1], e[0][1]])
        return {
            "daylight": (d[0][0], d[0][1], d[1][0], d[1][1]),
            "evening": (evening_X, evening_y, e[1][0], e[1][1]),
        }

    models = {
        "Fly brain, random wiring (6000 KCs, 7 random inputs each)": (
            16,
            lambda n, s: m.MushroomBody(n, n_kc=6000, unit=True, seed=s),
        ),
        "Fly brain, FlyWire wiring (both mushroom bodies)": (
            16,
            lambda n, s: C.FlyConnectome(n, wiring, seed=s),
        ),
        "Control: FlyWire wiring shuffled": (
            16,
            lambda n, s: C.FlyConnectome(n, wiring, seed=s, shuffle=True),
        ),
        "Standard neural net (32x32)": (32, lambda n, s: m.MLP(n, seed=s)),
    }
    cache, rows = {}, []
    for name, (side, make) in models.items():
        if side not in cache:
            cache[side] = sets(side)
        row = {"model": name}
        for split, (X, y, Xt, yt) in cache[side].items():
            accs = [float((make(X.shape[1], s).fit(X, y).predict(Xt) == yt).mean()) for s in SEEDS]
            row[split] = {"mean": float(np.mean(accs)), "std": float(np.std(accs)), "runs": accs}
        rows.append(row)
        print(
            f"{name:58s} daylight {row['daylight']['mean']:4.0%} ± {row['daylight']['std']:3.0%}"
            f" | evening {row['evening']['mean']:4.0%} ± {row['evening']['std']:3.0%}"
        )
    probe = C.FlyConnectome(768, wiring)
    meta = {
        "projection_neurons": probe.n_pn,
        "kenyon_cells": probe.n_kc,
        "connections": probe.n_syn,
        "glomerulus_channels": probe.n_glom,
        "min_synapses": C.MIN_SYN,
    }
    print(meta)
    a.out.write_text(json.dumps({"wiring": meta, "results": rows}, indent=2) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
