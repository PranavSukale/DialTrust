"""Classical OpenCV gauge reader.

Independence rule: this module must not import anything from dialtrust.renderer.
It receives only the image and the printed scale spec (scale_type, vmin, vmax).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .scale import LIMIT_MARGIN_F, fraction_to_value

RING_RADII = (0.81, 0.83, 0.85)  # where the tick marks live, as a fraction of bezel radius
NEEDLE_MIN_PX = 80
NEEDLE_MAX_SPREAD_DEG = 4.0
CENTER_TOL = 0.03


@dataclass
class GaugeReading:
    ok: bool
    reason: str = ""
    value: float | None = None
    fraction: float | None = None
    needle_deg: float | None = None
    diagnostics: dict = field(default_factory=dict)


def _fail(reason: str, **diag) -> GaugeReading:
    return GaugeReading(False, reason, diagnostics=diag)


def locate_dial(bgr: np.ndarray):
    """Bezel centre and radius from the largest near-circular dark blob."""
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    best = None
    # The bezel is much darker than most backgrounds; sweep thresholds and keep the
    # largest near-circular blob (a threshold that merges bezel and background is non-circular).
    for t in (50, 70, 90, 110, 130):
        _, dark = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY_INV)
        cnts, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            a, per = cv2.contourArea(c), cv2.arcLength(c, True)
            if a < 20000 or per == 0:
                continue
            circ = 4 * math.pi * a / per ** 2
            if circ > 0.8 and (best is None or a > best[0]):
                (x, y), r = cv2.minEnclosingCircle(c)
                best = (a, x, y, r)
    return None if best is None else best[1:]


def _red_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    return (((h <= 10) | (h >= 170)) & (s > 120) & (v > 70)).astype(np.uint8) * 255


def find_hub(red: np.ndarray, R: float):
    k = int(2 * round(0.045 * R) + 1)
    opened = cv2.morphologyEx(red, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = cv2.moments(opened, binaryImage=True)
    if m["m00"] < 50:
        return None
    return m["m10"] / m["m00"], m["m01"] / m["m00"]


def scale_end_angles(gray: np.ndarray, cx: float, cy: float, R: float):
    """Find first/last tick angle (deg clockwise from top, unwrapped) from the tick ring."""
    n = 3600
    th = np.deg2rad(np.arange(n) * 360.0 / n)
    prof = None
    for fr in RING_RADII:
        xs = (cx + fr * R * np.sin(th)).astype(np.float32)
        ys = (cy - fr * R * np.cos(th)).astype(np.float32)
        s = cv2.remap(gray, xs.reshape(1, -1), ys.reshape(1, -1), cv2.INTER_LINEAR).ravel()
        prof = s if prof is None else np.maximum(prof, s)  # dark only if dark at every radius
    thr = 0.5 * (float(np.median(prof)) + float(np.percentile(prof, 2)))
    dark = prof < thr
    if dark.sum() < 4 or dark.all():
        return None
    # rotate so index 0 is bright, then collect runs
    start = int(np.argmin(dark))
    d = np.roll(dark, -start)
    runs, i = [], 0
    while i < n:
        if d[i]:
            j = i
            while j < n and d[j]:
                j += 1
            if j - i >= 2:
                runs.append((i, j - 1))
            i = j
        else:
            i += 1
    if len(runs) < 3:
        return None
    # centres are ascending (runs were collected in rolled order); degrees, may exceed 360
    c = [((a + b) / 2 + start) * 360.0 / n for a, b in runs]
    # largest angular gap is the bottom gap that the sweep does not cover
    gaps = [c[k + 1] - c[k] for k in range(len(c) - 1)] + [c[0] + 360 - c[-1]]
    gi = int(np.argmax(gaps))  # gap after tick gi
    ordered = c[gi + 1:] + [x + 360 for x in c[:gi + 1]]
    return ordered[0], ordered[-1], len(ordered)


def read_gauge(bgr: np.ndarray, spec: dict) -> GaugeReading:
    loc = locate_dial(bgr)
    if loc is None:
        return _fail("dial_not_found")
    bx, by, R = loc
    red = _red_mask(bgr)
    hub = find_hub(red, R)
    if hub is None:
        return _fail("needle_not_found", why="no hub")
    cx, cy = hub
    off = math.hypot(cx - bx, cy - by) / R
    if off > CENTER_TOL:
        return _fail("center_inconsistent", offset_frac=off)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ends = scale_end_angles(gray, cx, cy, R)
    if ends is None:
        return _fail("scale_not_found")
    a0, a1, nticks = ends
    sweep = a1 - a0
    if not (200 < sweep < 340):
        return _fail("scale_not_found", sweep=sweep)

    ys, xs = np.nonzero(red)
    dx, dy = xs - cx, ys - cy
    r = np.hypot(dx, dy)
    sel = (r > 0.22 * R) & (r < 0.80 * R)
    if sel.sum() < NEEDLE_MIN_PX:
        return _fail("needle_not_found", pixels=int(sel.sum()))
    ang = np.degrees(np.arctan2(dx[sel], -dy[sel]))
    mean = math.degrees(math.atan2(np.sin(np.radians(ang)).mean(), np.cos(np.radians(ang)).mean()))
    dev = (ang - mean + 180) % 360 - 180
    spread = float(dev.std())
    ann = np.zeros_like(red)
    ann[ys[sel], xs[sel]] = 255
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(ann)
    big = int(sum(1 for k in range(1, n_cc) if stats[k, cv2.CC_STAT_AREA] >= 15))
    diag = {"pixels": int(sel.sum()), "spread_deg": spread, "components": big,
            "ticks": nticks, "sweep_deg": sweep, "R": R, "centre": (cx, cy)}
    if spread > NEEDLE_MAX_SPREAD_DEG or big != 1:
        return GaugeReading(False, "ambiguous_needle", needle_deg=mean, diagnostics=diag)

    rel = (mean - a0) % 360
    if rel > sweep + (360 - sweep) / 2:
        rel -= 360
    f = rel / sweep
    if f < -0.05 or f > 1.05:
        return GaugeReading(False, "needle_outside_scale", fraction=f, needle_deg=mean, diagnostics=diag)
    f = min(max(f, 0.0), 1.0)
    val = fraction_to_value(f, spec)
    if f < LIMIT_MARGIN_F or f > 1 - LIMIT_MARGIN_F:
        return GaugeReading(False, "at_scale_limit", val, f, mean, diag)
    return GaugeReading(True, "", val, f, mean, diag)
