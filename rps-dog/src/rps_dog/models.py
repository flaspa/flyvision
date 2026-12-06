"""The two classifiers, copied from ~/Code/Drosophila/hackathon/rps_benchmark.py (same 16x16
RGB preprocessing): the fly mushroom body and a standard neural net (MLP, backprop)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["rock", "paper", "scissors", "none"]
SIDE = 16  # images reduced to 16x16 RGB = 768 inputs, the same for every model


NORMALIZE = True  # per-photo brightness/colour normalisation (robust to lighting changes)


def norm_img(x: np.ndarray) -> np.ndarray:
    """One photo (768 values, RGB interleaved): each colour channel to mean 0, then the whole
    photo to standard deviation 1. A darker or bluer room then looks the same to the models."""
    if not NORMALIZE:
        return x
    c = x.reshape(-1, 3)
    c = c - c.mean(0)
    return (c / (c.std() + 1e-3)).ravel()


# Auto-orientation: the camera was turned upside down several times while the photos were
# taken (2026-12-05: 24 of 40 training photos per class one way, 16 the other). Every photo,
# and every live frame, is turned to one common orientation: the one whose 32x32 grey picture
# matches ORIENT_REF better, upright or rotated 180 degrees.
ORIENT_REF: np.ndarray | None = None
LAST_FLIPPED = False  # was the last photo given to upright() turned?
# Turn each training photo to the reference orientation. Off when the photos are known to be
# right side up (rps_grove_upright). Live camera frames are never turned automatically: the
# camera does not move during the demo, and a per-frame guess flipped hands and dark frames.
AUTO_ORIENT = True


def _grey(im: Image.Image) -> np.ndarray:
    a = np.asarray(im.convert("L").resize((32, 32), Image.BILINEAR), np.float32).ravel()
    a = a - a.mean()
    return a / (np.linalg.norm(a) + 1e-6)


def fit_orientation(data_dir: Path) -> int:
    """Learn the reference orientation from the empty-scene photos ("none"); returns how many
    of them were turned to match it."""
    global ORIENT_REF
    nones = sorted(Path(data_dir).glob("*/none/*.jpg"))
    if not nones:
        return 0
    with Image.open(nones[0]) as im:
        seed = _grey(im)
    keep, turned = [], 0
    for f in nones:
        with Image.open(f) as im:
            a, b = _grey(im), _grey(im.rotate(180))
        keep.append(a if a @ seed >= b @ seed else b)
        turned += int(a @ seed < b @ seed)
    ref = np.mean(keep, 0)
    ORIENT_REF = ref / (np.linalg.norm(ref) + 1e-6)
    return turned


def upright(im: Image.Image) -> Image.Image:
    """``im`` turned 180 degrees if that matches the reference orientation better."""
    global LAST_FLIPPED
    if ORIENT_REF is None:
        return im
    flipped = im.rotate(180)
    LAST_FLIPPED = bool(_grey(flipped) @ ORIENT_REF > _grey(im) @ ORIENT_REF)
    return flipped if LAST_FLIPPED else im


def load(split_dir: Path, side: int | None = None):
    side = side or SIDE
    X, y = [], []
    for ci, c in enumerate(CLASSES):
        for f in sorted((split_dir / c).glob("*.jpg")):
            with Image.open(f) as im:
                rgb = im.convert("RGB")
                small = (upright(rgb) if AUTO_ORIENT else rgb).resize((side, side), Image.BILINEAR)
            X.append(norm_img(np.asarray(small, dtype=np.float32).ravel() / 255))
            y.append(ci)
    return np.array(X), np.array(y)


class MushroomBody:
    def __init__(self, n_in, n_kc=2000, claws=7, active=0.05, seed=0, unit=False):
        # unit: scale each class's stored Kenyon-cell pattern to the same length, so a gesture
        # whose photos light up more cells (paper) does not win by default
        self.unit = unit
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
        M = self.M / np.linalg.norm(self.M, axis=1, keepdims=True) if self.unit else self.M
        return (self.code(X).astype(np.float32) @ M.T).argmax(1)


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


def prep(jpeg: bytes, rotate: int = 0, side: int | None = None) -> np.ndarray:
    """One camera JPEG -> the same 768-value input as ``load`` (1 x 768). ``rotate``: degrees
    counter-clockwise, for a camera mounted differently from when the photos were taken."""
    with Image.open(io.BytesIO(jpeg)) as im:
        rgb = im.convert("RGB")
        if rotate:
            rgb = rgb.rotate(rotate)
        small = rgb.resize((side or SIDE, side or SIDE), Image.BILINEAR)  # fixed orientation
    return norm_img(np.asarray(small, dtype=np.float32).ravel() / 255)[None, :]
