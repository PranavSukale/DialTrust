"""Single-factor pixel perturbations. Each takes the finished base image and changes one thing.

Severity levels (1, 2, 3) are fixed here, a priori, and are not tuned against any reader.
A perturbation that would make the true answer indeterminate raises Indeterminate; the engine
records it in the rejection ledger instead of silently skipping it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

PIXEL_FACTORS = ("glare", "motion_blur", "perspective_tilt", "low_light", "needle_occlusion",
                 "jpeg_compression", "background_clutter")
FACTORS = PIXEL_FACTORS + ("needle_near_boundary",)
LEVELS = (1, 2, 3)

# Severity tables. Index 0 is level 1.
GLARE_RADIUS = (0.35, 0.55, 0.80)        # blob radius as a fraction of dial radius
GLARE_ALPHA = (0.45, 0.70, 0.92)         # peak blend toward white
BLUR_LEN = (0.04, 0.08, 0.14)            # motion-blur length as a fraction of dial radius
TILT_DEG = (10.0, 20.0, 32.0)
LOW_GAIN = (0.55, 0.35, 0.20)
LOW_NOISE = (1.5, 3.0, 5.0)              # gaussian sigma in 8-bit levels
JPEG_Q = (60, 30, 10)
CLUTTER_ITEMS = (8, 20, 40)
OCCLUDE_SPAN = ((0.60, 0.76), (0.44, 0.78), (0.28, 0.80))   # span along the needle, fraction of tip length
BOUNDARY_DIST = (0.20, 0.08, -0.08)      # meters: pointer distance to a digit boundary; negative = crossed
GLARE_TRIES = 40


class Indeterminate(Exception):
    """The perturbation (with the chosen random placement) would make the true answer indeterminate."""


@dataclass
class OpResult:
    image: np.ndarray
    params: dict = field(default_factory=dict)
    file_bytes: bytes | None = None        # set when the on-disk format is not PNG (JPEG)
    ext: str = ".png"


def _median_r(layout) -> float:
    return float(np.median([d["R"] for d in layout["dials"]]))


def needle_points(d: dict, n: int = 14) -> np.ndarray:
    """Points along the needle from 0.22*tip to the tip, in pixel coordinates."""
    s = np.linspace(0.22 * d["tip"], d["tip"], n)
    t = math.radians(d["theta"])
    return np.stack([d["cx"] + s * math.sin(t), d["cy"] - s * math.cos(t)], axis=1)


# ------------------------------------------------------------------ glare

def _glare_alpha(xx, yy, gx, gy, a, b, phi, amax):
    c, s = math.cos(phi), math.sin(phi)
    u = (xx - gx) * c + (yy - gy) * s
    v = -(xx - gx) * s + (yy - gy) * c
    q = (u / a) ** 2 + (v / b) ** 2
    return amax * np.exp(-1.5 * q)


def glare(img, level, rng, layout) -> OpResult:
    h, w = img.shape[:2]
    amax, rr = GLARE_ALPHA[level - 1], GLARE_RADIUS[level - 1]
    for attempt in range(GLARE_TRIES):
        d = layout["dials"][int(rng.integers(len(layout["dials"])))]
        ang, dist = rng.uniform(0, 2 * math.pi), rng.uniform(0, 0.8) * d["R"]
        gx, gy = d["cx"] + dist * math.cos(ang), d["cy"] + dist * math.sin(ang)
        b = rr * d["R"]
        a = b * rng.uniform(1.0, 1.7)
        phi = rng.uniform(0, math.pi)
        ok = True
        for nd in layout["dials"]:
            pts = needle_points(nd)
            al = _glare_alpha(pts[:, 0], pts[:, 1], gx, gy, a, b, phi, amax)
            if al[-2] > 0.5 or (al <= 0.5).mean() < 0.5:     # tip must stay visible, most of the shaft too
                ok = False
                break
        if ok:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            al = _glare_alpha(xx, yy, gx, gy, a, b, phi, amax)[..., None].astype(np.float32)
            out = img.astype(np.float32) * (1 - al) + np.array([250, 252, 255], np.float32) * al
            return OpResult(np.clip(out, 0, 255).astype(np.uint8),
                            {"peak_alpha": amax, "radius_frac": rr, "centre": [round(gx, 1), round(gy, 1)],
                             "attempts": attempt + 1})
    raise Indeterminate("glare covered a needle tip in every placement tried")


# ------------------------------------------------------------------ motion blur

def motion_blur(img, level, rng, layout) -> OpResult:
    L = int(round(BLUR_LEN[level - 1] * _median_r(layout)))
    L += 1 - L % 2
    ang = float(rng.uniform(0, 180))
    k = np.zeros((L, L), np.float32)
    k[L // 2, :] = 1.0
    m = cv2.getRotationMatrix2D(((L - 1) / 2, (L - 1) / 2), ang, 1.0)
    k = cv2.warpAffine(k, m, (L, L), flags=cv2.INTER_LINEAR)
    k /= k.sum()
    out = cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REPLICATE)
    return OpResult(out, {"length_px": L, "angle_deg": round(ang, 1)})


# ------------------------------------------------------------------ perspective tilt

def perspective_tilt(img, level, rng, layout) -> OpResult:
    """Tilt the picture plane about an axis through its centre (a camera looking at a tilted panel)."""
    h, w = img.shape[:2]
    deg = TILT_DEG[level - 1] * (1 if rng.random() < 0.5 else -1)
    axis = "x" if rng.random() < 0.5 else "y"
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    f = 3.0 * max(w, h)                                   # camera distance to the plane, in pixels
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)

    def project(x, y):
        px, py = x - w / 2, y - h / 2
        if axis == "x":
            py, pz = c * py, s * py
        else:
            px, pz = c * px, -s * px
        z = f + pz
        return w / 2 + f * px / z, h / 2 + f * py / z

    dst = np.array([project(x, y) for x, y in src], np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    # keep every dial inside the frame: shrink about the centre only if the warp pushes one out
    corners = [(d["cx"] + sx * d["R"], d["cy"] + sy * d["R"]) for d in layout["dials"]
               for sx in (-1, 1) for sy in (-1, 1)]
    pc = cv2.perspectiveTransform(np.array(corners, np.float64)[None], H.astype(np.float64))[0]
    ex, ey = np.abs(pc[:, 0] - w / 2).max(), np.abs(pc[:, 1] - h / 2).max()
    sc = min(1.0, (w / 2 - 2) / ex, (h / 2 - 2) / ey)
    S = np.array([[sc, 0, (1 - sc) * w / 2], [0, sc, (1 - sc) * h / 2], [0, 0, 1.0]])
    out = cv2.warpPerspective(img, S @ H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return OpResult(out, {"degrees": deg, "axis": axis, "fit_scale": round(float(sc), 4)})

# ------------------------------------------------------------------ low light

def low_light(img, level, rng, layout) -> OpResult:
    g, sig = LOW_GAIN[level - 1], LOW_NOISE[level - 1]
    x = (img.astype(np.float32) / 255.0) ** 1.15 * g * 255.0
    x += rng.normal(0, sig, x.shape).astype(np.float32)
    return OpResult(np.clip(x, 0, 255).astype(np.uint8), {"gain": g, "noise_sigma": sig})


# ------------------------------------------------------------------ JPEG

def jpeg_compression(img, level, rng, layout) -> OpResult:
    q = JPEG_Q[level - 1]
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    assert ok
    data = buf.tobytes()
    return OpResult(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), {"quality": q}, data, ".jpg")


# ------------------------------------------------------------------ background clutter

_PALETTE = [(30, 30, 205), (20, 20, 20), (200, 120, 40), (60, 160, 60), (230, 230, 230), (120, 120, 120),
            (40, 180, 230), (180, 60, 150)]


def _protect_mask(shape, layout, margin=3):
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    for d in layout["dials"]:
        cv2.circle(m, (int(round(d["cx"])), int(round(d["cy"]))), int(math.ceil(d["R"] + margin)), 255, -1)
    for x0, y0, x1, y1 in layout["protect_boxes"]:
        cv2.rectangle(m, (int(x0), int(y0)), (int(x1), int(y1)), 255, -1)
    return m > 0


def background_clutter(img, level, rng, layout) -> OpResult:
    h, w = img.shape[:2]
    prot = _protect_mask(img.shape, layout)
    drawn = img.copy()
    n = CLUTTER_ITEMS[level - 1]
    thick_max = 2 + 2 * level
    kinds = []
    for _ in range(n):
        kind = ["line", "rect", "circle", "text", "cable"][int(rng.integers(5))]
        col = _PALETTE[int(rng.integers(len(_PALETTE)))]
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        t = int(rng.integers(1, thick_max + 1))
        S = 0.25 * min(w, h)
        if kind == "line":
            cv2.line(drawn, (x, y), (int(x + rng.uniform(-S, S)), int(y + rng.uniform(-S, S))), col, t, cv2.LINE_AA)
        elif kind == "rect":
            cv2.rectangle(drawn, (x, y), (int(x + rng.uniform(8, S)), int(y + rng.uniform(8, S))), col,
                          -1 if rng.random() < 0.5 else t)
        elif kind == "circle":
            cv2.circle(drawn, (x, y), int(rng.uniform(6, 0.3 * S + 6)), col, t if rng.random() < 0.6 else -1,
                       cv2.LINE_AA)
        elif kind == "text":
            s = "".join(str(int(v)) for v in rng.integers(0, 10, int(rng.integers(2, 6))))
            cv2.putText(drawn, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(0.4, 1.0 + 0.3 * level)),
                        col, t, cv2.LINE_AA)
        else:
            pts = np.array([[x + i * 20, y + int(rng.integers(-25, 26))] for i in range(int(rng.integers(3, 8)))],
                           np.int32)
            cv2.polylines(drawn, [pts], False, col, t + 1, cv2.LINE_AA)
        kinds.append(kind)
    out = np.where(prot[..., None], img, drawn)
    return OpResult(out, {"items": n, "max_thickness": thick_max, "kinds": sorted(set(kinds))})


# ------------------------------------------------------------------ needle occlusion

_STICKER = [(60, 200, 230), (150, 150, 150), (200, 120, 40), (90, 90, 90), (80, 170, 80)]


def needle_occlusion(img, level, rng, layout) -> OpResult:
    d = layout["dials"][int(rng.integers(len(layout["dials"])))]
    s0, s1 = OCCLUDE_SPAN[level - 1]
    cols = [c for c in _STICKER if np.abs(np.array(c) - np.array(d["needle_bgr"])).sum() > 150]
    col = cols[int(rng.integers(len(cols)))]
    t = math.radians(d["theta"])
    ux, uy = math.sin(t), -math.cos(t)
    nx, ny = -uy, ux
    hw = 0.10 * d["R"]
    a, b = s0 * d["tip"], s1 * d["tip"]
    pts = np.array([(d["cx"] + ux * s + nx * lat, d["cy"] + uy * s + ny * lat)
                    for s, lat in ((a, hw), (b, hw), (b, -hw), (a, -hw))], np.float64)
    out = img.copy()
    cv2.fillConvexPoly(out, np.round(pts).astype(np.int32), col, cv2.LINE_AA)
    return OpResult(out, {"dial_k": d["k"], "span_frac": [s0, s1], "needle_hidden_frac": round(s1 - s0, 3),
                          "tip_visible_frac": round(1 - s1, 3), "colour_bgr": list(col),
                          "polygon": [[round(float(x), 1), round(float(y), 1)] for x, y in pts]})


PIXEL_OPS = {"glare": glare, "motion_blur": motion_blur, "perspective_tilt": perspective_tilt,
             "low_light": low_light, "needle_occlusion": needle_occlusion,
             "jpeg_compression": jpeg_compression, "background_clutter": background_clutter}
