"""Hash-based deduplication. Exact (SHA-256) and perceptual (dHash).

Rules, applied by the dataset pipeline:
- exact: identical bytes anywhere in the dataset.
- cross-base near duplicate: two images of different base images, same family, within HAMMING_MAX bits.
- twin vs its own base: the pixels must change measurably (mean absolute difference >= MIN_MAD, or at
  least MIN_FRAC of the pixels moved by more than PIXEL_DELTA; the second test catches changes confined to
  one dial).
- adjacent levels of one factor must be distinguishable (LEVEL_MAD / LEVEL_FRAC).
Twins of the same base are close in dHash by design (they differ in one factor), so dHash is not
used within a base.
"""
from __future__ import annotations

import cv2
import numpy as np

HASH_SIZE = 16               # 16 rows x 17 columns -> 256 bits
HAMMING_MAX = 10
MIN_MAD = 0.5                # mean absolute gray difference vs the base, in 8-bit levels
MIN_FRAC = 2e-4              # or: fraction of pixels that changed by more than PIXEL_DELTA gray levels
PIXEL_DELTA = 20
LEVEL_MAD = 0.3              # adjacent severity levels of one factor must differ at least this much
LEVEL_FRAC = 1e-4


def dhash(img: np.ndarray, size: int = HASH_SIZE) -> int:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (s[:, 1:] > s[:, :-1]).ravel()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def hash_hex(v: int, size: int = HASH_SIZE) -> str:
    return f"{v:0{size * size // 4}x}"


def mad(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute grayscale difference. Images must have the same shape."""
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(np.abs(ga - gb).mean())


def change_stats(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(mean absolute gray difference, fraction of pixels differing by more than PIXEL_DELTA)."""
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    d = np.abs(ga - gb)
    return float(d.mean()), float((d > PIXEL_DELTA).mean())


def meaningful_change(a: np.ndarray, b: np.ndarray) -> bool:
    m, f = change_stats(a, b)
    return m >= MIN_MAD or f >= MIN_FRAC


def distinguishable_levels(a: np.ndarray, b: np.ndarray) -> bool:
    m, f = change_stats(a, b)
    return m >= LEVEL_MAD or f >= LEVEL_FRAC


def find_cross_base_duplicates(items: list[dict]) -> list[tuple[str, str, int]]:
    """items: dicts with image_id, base_id, family, dhash (int). Returns (kept_id, dropped_id, distance).

    Items are scanned in the order given; the later item is the one dropped.
    """
    out, kept = [], []
    for it in items:
        dup = None
        for k in kept:
            if k["family"] == it["family"] and k["base_id"] != it["base_id"]:
                d = hamming(k["dhash"], it["dhash"])
                if d <= HAMMING_MAX and (dup is None or d < dup[1]):
                    dup = (k["image_id"], d)
        if dup:
            out.append((dup[0], it["image_id"], dup[1]))
        else:
            kept.append(it)
    return out
