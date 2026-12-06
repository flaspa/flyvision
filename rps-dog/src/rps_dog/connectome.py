"""The fly brain with real wiring: projection neuron -> Kenyon cell synapses from FlyWire.

Built from the FAFB v783 release files on this computer (classification.csv.gz,
consolidated_cell_types.csv.gz, connections_princeton.csv.gz from the FlyWire Codex download
page); nothing from FlyWire is stored in this repository. The extracted matrices are cached in
~/.cache/rps-dog/ so later starts take well under a second.

The model, per side (the fly has two mushroom bodies, each with one APL neuron):

    image (16x16 RGB, 768 values)
      -> 76 glomerulus channels: a fixed random mix of all pixels per channel. The fly smells
         rather than sees, so this step has no biological counterpart; projection neurons of
         the same glomerulus (cell type) share one channel, as they share their receptor input.
      -> projection neurons (149 right, 147 left) -> Kenyon cells (2,382 right, 2,368 left)
         through the real synapses: pairs with at least 5 synapses (the Codex default), each
         Kenyon cell taking the synapse-weighted mean of its projection neurons
      -> APL: only the top 5% of each side's Kenyon cells stay active
      -> one-shot readout: each gesture stores the Kenyon cells its photos activated
         (scaled to the same length), as in the random-wiring fly brain.
"""

from __future__ import annotations

import collections
import csv
import gzip
from pathlib import Path

import numpy as np

from .models import CLASSES

FAFB = Path("~/Code/Drosophila/datasets/FAFB_v783").expanduser()
CACHE = Path("~/.cache/rps-dog/pn_kc_fafb_v783.npz").expanduser()
MIN_SYN = 5  # FlyWire Codex default: a pair counts as connected from 5 synapses
FILES = ("classification.csv.gz", "consolidated_cell_types.csv.gz", "connections_princeton.csv.gz")


def available(fafb: Path = FAFB) -> bool:
    return CACHE.exists() or all((fafb / f).exists() for f in FILES)


def load_wiring(fafb: Path = FAFB) -> dict:
    """{'right'|'left': (glomerulus index per PN, PN x KC synapse counts)}, plus 'glomeruli'."""
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=False)
        return {
            "glomeruli": list(z["glomeruli"]),
            "right": (z["right_ch"], z["right_W"]),
            "left": (z["left_ch"], z["left_W"]),
        }
    rows = csv.DictReader(gzip.open(fafb / "classification.csv.gz", "rt"))
    cls = {r["root_id"]: (r["class"], r["side"]) for r in rows}
    types = {
        r["root_id"]: r["primary_type"]
        for r in csv.DictReader(gzip.open(fafb / "consolidated_cell_types.csv.gz", "rt"))
    }
    pn = {k for k, (c, _) in cls.items() if c == "ALPN"}
    kc = {k for k, (c, _) in cls.items() if c == "Kenyon_Cell"}
    syn: dict[tuple[str, str], int] = collections.defaultdict(int)
    for r in csv.DictReader(gzip.open(fafb / "connections_princeton.csv.gz", "rt")):
        if r["pre_root_id"] in pn and r["post_root_id"] in kc:  # summed over neuropils
            syn[(r["pre_root_id"], r["post_root_id"])] += int(r["syn_count"])
    syn = {k: v for k, v in syn.items() if v >= MIN_SYN}
    glom = sorted({types.get(a, a) for a, _ in syn})
    out: dict = {"glomeruli": glom}
    for side in ("right", "left"):  # the side of the Kenyon cell's mushroom body
        kcs = sorted({b for _, b in syn if cls[b][1] == side})
        pns = sorted({a for a, b in syn if cls[b][1] == side})
        pi, ki = {p: i for i, p in enumerate(pns)}, {k: i for i, k in enumerate(kcs)}
        W = np.zeros((len(pns), len(kcs)), np.float32)
        for (a, b), v in syn.items():
            if b in ki:
                W[pi[a], ki[b]] = v
        out[side] = (np.array([glom.index(types.get(p, p)) for p in pns]), W)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE,
        glomeruli=np.array(glom),
        right_ch=out["right"][0],
        right_W=out["right"][1],
        left_ch=out["left"][0],
        left_W=out["left"][1],
    )
    return out


def shuffled(W: np.ndarray, seed: int = 0) -> np.ndarray:
    """Control: the same connections per Kenyon cell and per projection neuron, and the same
    synapse counts, joined at random."""
    rng = np.random.default_rng(seed)
    pre, post = np.nonzero(W)
    w = W[pre, post]
    perm = rng.permutation(len(pre))
    S = np.zeros_like(W)
    np.add.at(S, (pre[perm], post), w[perm])
    return S


class FlyConnectome:
    def __init__(self, n_in, wiring=None, active=0.05, seed=0, shuffle=False):
        wiring = wiring or load_wiring()
        self.n_glom = len(wiring["glomeruli"])
        self.active = active
        self.sides = []
        for side in ("right", "left"):
            ch, W = wiring[side]
            if shuffle:
                W = shuffled(W, seed)
            self.sides.append((ch, W / np.maximum(W.sum(0, keepdims=True), 1)))
        rng = np.random.default_rng(seed)
        self.R = rng.standard_normal((n_in, self.n_glom)).astype(np.float32)
        self.n_kc = sum(W.shape[1] for _, W in self.sides)
        self.n_pn = sum(W.shape[0] for _, W in self.sides)
        self.n_syn = int(sum((W > 0).sum() for _, W in self.sides))

    def _glomeruli(self, X):
        return ((X - self.mu) / self.sd) @ self.R / self.scale

    def code(self, X):
        G = self._glomeruli(X)
        out = []
        for ch, Wn in self.sides:  # each mushroom body with its own APL
            A = G[:, ch] @ Wn
            k = max(1, round(self.active * A.shape[1]))
            idx = np.argpartition(-A, k - 1, axis=1)[:, :k]
            K = np.zeros_like(A, dtype=bool)
            np.put_along_axis(K, idx, True, axis=1)
            out.append(K)
        return np.concatenate(out, 1)

    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 0.05
        self.scale = (((X - self.mu) / self.sd) @ self.R).std() + 1e-6
        K = self.code(X)
        M = np.stack([K[y == c].mean(0) for c in range(len(CLASSES))])
        self.M = M / np.linalg.norm(M, axis=1, keepdims=True)
        return self

    def predict(self, X):
        return (self.code(X).astype(np.float32) @ self.M.T).argmax(1)
