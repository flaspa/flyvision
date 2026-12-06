"""Background subtraction: does taking away the empty scene help the app's three models?

Every photo is normalised as in the app; a background (empty-scene photos, normalised the same
way) is then subtracted, so the empty scene becomes almost zero and a gesture keeps mostly the
hand. Test photos never go into a background. Backgrounds:
  mean      one per session: the mean of its empty-scene training photos
  nearest   per photo: the session's empty-scene training photo that matches it best outside
            the hand (smallest median difference), like the background the app keeps live,
            taken just before the hand came in
Inputs:
  original  the photo, as the app uses it now (no background)
  minus     photo - background
  both      photo and photo - background side by side (twice the inputs)
  gate      the hand gate: if photo and background hardly differ (mean |difference| below a
            threshold set from the training photos) the answer is "none"; otherwise the
            model decides (trained on the photos as they are, or on "both")

Tests (mean over 3 seeds):
  daylight   daylight train (160) -> daylight test (80)
  evening    all daylight (240) + evening train (160) -> evening test (80), as in the app
  new scene  daylight only (240) -> evening test (80): a scene the models never saw, its
             backgrounds from the evening empty-scene photos (as the app's resample button)
  live empty the 16 empty-scene frames from 2026-12-05 that the models read as scissors:
             background from the first 8, the share of the last 8 read as "none" (models
             trained as in "evening")

    uv run python demos/rps-dog/docs/bgsub_eval.py [--datasets DIR] [--live DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from rps_dog import connectome as C
from rps_dog import models as m

SEEDS = (0, 1, 2)
NONE = m.CLASSES.index("none")
VARIANTS = (
    "original",
    "minus (mean)",
    "both (mean)",
    "minus (nearest)",
    "both (nearest)",
    "gate + original",
    "gate + both",
)


def nearest_bg(X, pool):
    """Per photo, the photo of ``pool`` with the smallest median |difference| over pixels (the
    hand covers well under half the picture). A photo never picks itself."""
    out = np.empty_like(X)
    for i in range(0, len(X), 32):
        D = np.median(np.abs(X[i : i + 32, None, :] - pool[None]), axis=2)
        D[D == 0] = np.inf
        out[i : i + 32] = pool[D.argmin(1)]
    return out


def dist(X, bg):
    return np.abs(X - bg).mean(1)


def features(v, X, bg):
    if v == "original" or v == "gate + original":
        return X
    if v.startswith("minus"):
        return X - bg
    return np.concatenate([X, X - bg], 1)


def load_jpegs(folder: Path, side: int):
    return np.concatenate([m.prep(f.read_bytes(), 0, side) for f in sorted(folder.glob("*.jpg"))])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--datasets", type=Path, default=Path("~/Code/Drosophila/datasets").expanduser()
    )
    ap.add_argument("--live", type=Path, default=None, help="folder of live empty-scene frames")
    ap.add_argument("--fafb", type=Path, default=C.FAFB)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "bgsub.json")
    a = ap.parse_args()
    m.AUTO_ORIENT = False  # rps_grove_upright: every photo right side up, as in the app
    day, eve = a.datasets / "rps_grove_upright", a.datasets / "rps_grove_session2"
    wiring = C.load_wiring(a.fafb) if C.available(a.fafb) else None
    models = {
        "Fly brain (random wiring)": (16, lambda n, s: m.MushroomBody(n, 6000, unit=True, seed=s)),
        "Standard neural net": (32, lambda n, s: m.MLP(n, seed=s)),
    }
    if wiring:
        models["Fly brain (FlyWire wiring)"] = (16, lambda n, s: C.FlyConnectome(n, wiring, seed=s))
    rows, gates = [], {}
    for name, (side, make) in models.items():
        dtr, dte = m.load(day / "train", side), m.load(day / "test", side)
        etr, ete = m.load(eve / "train", side), m.load(eve / "test", side)
        dall = (np.concatenate([dtr[0], dte[0]]), np.concatenate([dtr[1], dte[1]]))
        pool = {k: X[y == NONE] for k, (X, y) in {"dtr": dtr, "dall": dall, "etr": etr}.items()}
        bgs = {  # (train photos, background) per piece, per background kind
            "mean": {
                "dtr": pool["dtr"].mean(0),
                "dte": pool["dtr"].mean(0),
                "dall": pool["dall"].mean(0),
                "etr": pool["etr"].mean(0),
                "ete": pool["etr"].mean(0),
            },
            "nearest": {
                "dtr": nearest_bg(dtr[0], pool["dtr"]),
                "dte": nearest_bg(dte[0], pool["dtr"]),
                "dall": nearest_bg(dall[0], pool["dall"]),
                "etr": nearest_bg(etr[0], pool["etr"]),
                "ete": nearest_bg(ete[0], pool["etr"]),
            },
        }
        data = {"dtr": dtr, "dte": dte, "dall": dall, "etr": etr, "ete": ete}
        splits = {
            "daylight": (["dtr"], "dte"),
            "evening": (["dall", "etr"], "ete"),
            "new scene": (["dall"], "ete"),
        }
        live = load_jpegs(a.live, side) if a.live else None
        for v in VARIANTS:
            kind = "mean" if "(mean)" in v else "nearest"
            row = {"model": name, "input": v}
            for t, (train, test) in splits.items():
                X = np.concatenate([features(v, data[k][0], bgs[kind][k]) for k in train])
                y = np.concatenate([data[k][1] for k in train])
                Xt, yt = features(v, data[test][0], bgs[kind][test]), data[test][1]
                if v.startswith("gate"):  # threshold between empty and hand, training photos
                    d = np.concatenate([dist(data[k][0], bgs[kind][k]) for k in train])
                    T = (np.percentile(d[y == NONE], 95) + np.percentile(d[y != NONE], 5)) / 2
                    empty = dist(data[test][0], bgs[kind][test]) < T
                    gates[f"{name}, {t}"] = round(float(T), 3)
                accs, per = [], []
                for s in SEEDS:
                    model = make(X.shape[1], s).fit(X, y)
                    p = model.predict(Xt)
                    if v.startswith("gate"):
                        p = np.where(empty, NONE, p)
                    accs.append(float((p == yt).mean()))
                    per.append([float((p[yt == k] == k).mean()) for k in range(4)])
                    if t == "evening" and live is not None and s == 0:
                        lbg = live[:8].mean(0)
                        pl = model.predict(features(v, live[8:], lbg))
                        if v.startswith("gate"):
                            pl = np.where(dist(live[8:], lbg) < T, NONE, pl)
                        row["live empty"] = float((pl == NONE).mean())
                row[t] = float(np.mean(accs))
                row[t + " per class"] = dict(
                    zip(m.CLASSES, np.mean(per, 0).round(3).tolist(), strict=True)
                )
            rows.append(row)
            print(
                f"{name:27s} {v:16s} daylight {row['daylight']:4.0%} | evening "
                f"{row['evening']:4.0%} | new scene {row['new scene']:4.0%}"
                + (f" | live empty->none {row['live empty']:4.0%}" if "live empty" in row else ""),
                flush=True,
            )
        if side == 32:
            print("  mean |photo - background| (5th/50th/95th percentile), evening test:")
            for kind in ("mean", "nearest"):
                d = dist(ete[0], bgs[kind]["ete"])
                print(
                    f"    {kind:8s}"
                    + "  ".join(
                        f"{c} "
                        + "/".join(f"{q:.2f}" for q in np.percentile(d[ete[1] == k], (5, 50, 95)))
                        for k, c in enumerate(m.CLASSES)
                    )
                )
            if live is not None:
                d = dist(live[8:], live[:8].mean(0))
                print(f"    live empty frames vs live background: {d.min():.3f}-{d.max():.3f}")
    print("gate thresholds:", gates)
    a.out.write_text(json.dumps({"results": rows, "gate_thresholds": gates}, indent=2) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
