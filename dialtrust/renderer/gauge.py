"""Family A renderer. Draws a gauge from GaugeParams using OpenCV primitives only."""
from __future__ import annotations

import math

import cv2
import numpy as np

from .params import SWEEP_DEG, SWEEP_START_DEG, GaugeParams

FONT = cv2.FONT_HERSHEY_SIMPLEX
SH = 4  # sub-pixel shift bits
NEEDLE_BGR = (30, 30, 205)
INK = (25, 25, 25)
SEC_INK = (170, 70, 20)

# Geometry as fractions of bezel radius R.
TICK_OUT, TICK_MAJOR_IN, TICK_MINOR_IN = 0.86, 0.72, 0.80
LABEL_R, SEC_LABEL_R, NEEDLE_LEN, HUB_R, TAIL_LEN = 0.60, 0.40, 0.66, 0.07, 0.14

FACES = [(250, 250, 250), (235, 245, 250), (225, 240, 245), (240, 240, 235), (245, 238, 230)]


def _p(x: float, y: float) -> tuple[int, int]:
    return int(round(x * (1 << SH))), int(round(y * (1 << SH)))


def _polar(cx, cy, r, theta_deg):
    t = math.radians(theta_deg)
    return cx + r * math.sin(t), cy - r * math.cos(t)


def _line(img, a, b, color, thick):
    cv2.line(img, _p(*a), _p(*b), color, thick, cv2.LINE_AA, SH)


def _circle(img, c, r, color, thick=-1):
    cv2.circle(img, _p(*c), int(round(r * (1 << SH))), color, thick, cv2.LINE_AA, SH)


def _text(img, s, cx, cy, scale, color, thick):
    (w, h), _ = cv2.getTextSize(s, FONT, scale, thick)
    cv2.putText(img, s, (int(round(cx - w / 2)), int(round(cy + h / 2))), FONT, scale, color, thick, cv2.LINE_AA)


def _fmt(x: float) -> str:
    return f"{x:g}"


def _nice_step(span: float) -> float:
    for mag in (0.01, 0.1, 1, 10, 100, 1000):
        for m in (1, 2, 5):
            step = m * mag
            if span / step <= 8:
                return step
    return span


def _background(rng, size):
    base = rng.integers(120, 215, size=3).astype(np.float32)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    grad = (xx * rng.uniform(-30, 30) + yy * rng.uniform(-30, 30))[..., None]
    img = base[None, None, :] + grad + rng.normal(0, 3, (size, size, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def gauge_geometry(p: GaugeParams) -> dict:
    """Seed-derived layout. Uses an RNG stream separate from the background."""
    rng = np.random.default_rng([p.seed, 1])
    R = float(rng.uniform(210, 236))
    c = p.size / 2
    return {
        "R": R,
        "cx": c + float(rng.uniform(-14, 14)),
        "cy": c + float(rng.uniform(-14, 14)),
        "face_ratio": float(rng.uniform(0.90, 0.94)),
        "face": FACES[int(rng.integers(len(FACES)))],
    }


def render_gauge(p: GaugeParams) -> np.ndarray:
    g = gauge_geometry(p)
    R, cx, cy = g["R"], g["cx"], g["cy"]
    img = _background(np.random.default_rng([p.seed, 0]), p.size)

    _circle(img, (cx, cy), R, (55, 52, 50))
    _circle(img, (cx, cy), R * g["face_ratio"], g["face"])

    maj_t = max(2, round(R / 75))
    min_t = max(1, round(R / 150))
    fs = R / 430.0
    ft = 2 if R > 200 else 1

    def tick(f, r_in, thick):
        th = SWEEP_START_DEG + SWEEP_DEG * f
        _line(img, _polar(cx, cy, R * r_in, th), _polar(cx, cy, R * TICK_OUT, th), INK, thick)

    if p.scale_type == "log":
        D = p.decades
        for k in range(D):
            for m in range(1, 10):
                f = (math.log10(m) + k) / D
                if m == 1:
                    tick(f, TICK_MAJOR_IN, maj_t)
                else:
                    tick(f, TICK_MINOR_IN, min_t)
        tick(1.0, TICK_MAJOR_IN, maj_t)
        for k in range(D + 1):
            th = SWEEP_START_DEG + SWEEP_DEG * k / D
            x, y = _polar(cx, cy, R * LABEL_R, th)
            _text(img, _fmt(p.vmin * 10 ** k), x, y, fs, INK, ft)
    else:
        total = p.major_div * p.minor_div
        for i in range(total + 1):
            f = i / total
            tick(f, TICK_MAJOR_IN if i % p.minor_div == 0 else TICK_MINOR_IN,
                 maj_t if i % p.minor_div == 0 else min_t)
        for i in range(p.major_div + 1):
            f = i / p.major_div
            x, y = _polar(cx, cy, R * LABEL_R, SWEEP_START_DEG + SWEEP_DEG * f)
            _text(img, _fmt(round(p.vmin + f * (p.vmax - p.vmin), 9)), x, y, fs, INK, ft)

    if p.scale_type == "dual":
        s0, s1 = p.sec_a * p.vmin + p.sec_b, p.sec_a * p.vmax + p.sec_b
        step = _nice_step(s1 - s0)
        v = math.ceil(s0 / step - 1e-9) * step
        while v <= s1 + 1e-9:
            f = (v - s0) / (s1 - s0)
            th = SWEEP_START_DEG + SWEEP_DEG * f
            _line(img, _polar(cx, cy, R * 0.50, th), _polar(cx, cy, R * 0.54, th), SEC_INK, 1)
            x, y = _polar(cx, cy, R * SEC_LABEL_R, th)
            _text(img, _fmt(round(v, 6)), x, y, fs * 0.8, SEC_INK, 1)
            v += step

    _text(img, p.units, cx, cy + R * 0.50, fs * 1.2, INK, ft)
    if p.scale_type == "dual":
        _text(img, p.sec_units, cx, cy + R * 0.64, fs * 0.9, SEC_INK, 1)

    # Needle: tapered quad plus short tail and hub, all in needle red.
    th = p.theta()
    tip = _polar(cx, cy, R * NEEDLE_LEN, th)
    tail = _polar(cx, cy, R * TAIL_LEN, th + 180)
    ux, uy = math.sin(math.radians(th)), -math.cos(math.radians(th))
    nx, ny = -uy, ux
    hw, tw = 3.5, 1.2
    pts = [(tip[0] + nx * tw, tip[1] + ny * tw), (cx + nx * hw, cy + ny * hw),
           (tail[0] + nx * hw, tail[1] + ny * hw), (tail[0] - nx * hw, tail[1] - ny * hw),
           (cx - nx * hw, cy - ny * hw), (tip[0] - nx * tw, tip[1] - ny * tw)]
    cv2.fillConvexPoly(img, np.array([_p(*q) for q in pts], dtype=np.int32), NEEDLE_BGR, cv2.LINE_AA, SH)
    _circle(img, (cx, cy), R * HUB_R, NEEDLE_BGR)
    return img


def gauge_layout(p: GaugeParams) -> dict:
    """Pixel geometry for the perturbation engine. Mirrors render_gauge."""
    g = gauge_geometry(p)
    R = g["R"]
    return {"size": (p.size, p.size),
            "dials": [{"k": 0, "cx": g["cx"], "cy": g["cy"], "R": R, "theta": p.theta(),
                       "tip": NEEDLE_LEN * R, "tail": TAIL_LEN * R, "needle_w": 3.5,
                       "hub_r": HUB_R * R, "needle_bgr": NEEDLE_BGR}],
            "protect_boxes": []}
