"""Classical OpenCV meter reader (Family B). See docs/meter_spec.md.

Independence rule: this module imports nothing from dialtrust.renderer, reads no manifest or
parameter file, and receives only pixels. Constants below are written out again on purpose;
they come from the spec, not from the renderer.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

UNITS_MARGIN_MIN = 0.12      # spec section 7, rule 1 (dial 0)
DIAL_MARGIN_MIN = 0.15       # spec section 7, rule 3 (dials k >= 1)
SCAN_LO, SCAN_HI = 0.15, 0.65     # radial scan band, fraction of dial radius
FG_DIST = 90                 # BGR distance from face colour that counts as needle
MIN_DIALS, MAX_DIALS = 2, 8


@dataclass
class MeterReading:
    ok: bool
    reason: str = ""
    digits: list = field(default_factory=list)      # indexed by k, k=0 is the units dial
    value: int | None = None                        # reading R = sum d_k 10^k
    e: list = field(default_factory=list)           # measured pointer positions e_k
    margins: list = field(default_factory=list)
    angles_deg: list = field(default_factory=list)  # measured screen angles per dial k
    n_dials: int = 0
    mode: str = "carry"
    diagnostics: dict = field(default_factory=dict)


# ----------------------------------------------------------------- decoders (spec section 5)

def _dir(k: int) -> int:
    return 1 if k % 2 == 0 else -1


def angle_to_position(theta_deg: float, k: int) -> float:
    return ((_dir(k) * theta_deg) / 36.0) % 10.0


def decode_naive(e: list) -> list:
    return [int(math.floor(x)) % 10 for x in e]


def decode_carry_raw(e: list) -> list:
    """Plain form: d_k = round(e_k - e_{k-1}/10) mod 10. Wraps wrongly near 0/10 (spec section 5)."""
    d = [int(math.floor(e[0])) % 10]
    for k in range(1, len(e)):
        d.append(int(math.floor(e[k] - e[k - 1] / 10 + 0.5)) % 10)
    return d


def decode_carry(e: list) -> tuple[list, list]:
    """Resolved form. Returns digits and decision margins."""
    d = [int(math.floor(e[0])) % 10]
    m = [min(e[0] % 1, 1 - e[0] % 1)]
    q = e[0]
    for k in range(1, len(e)):
        x = (e[k] - q / 10) % 10
        r = math.floor(x + 0.5)
        m.append(0.5 - abs(x - r))
        d.append(int(r) % 10)
        q = d[k] + q / 10
    return d, m


def digits_to_value(d: list) -> int:
    return sum(x * 10 ** k for k, x in enumerate(d))


# ----------------------------------------------------------------- dial location

def _edge_support(edges: np.ndarray, x: float, y: float, r: float) -> float:
    """Fraction of the circle perimeter that has an edge pixel within +-2 px of radius r."""
    th = np.deg2rad(np.arange(0, 360, 3))
    hit = np.zeros(len(th), bool)
    h, w = edges.shape
    for dr in (-2, -1, 0, 1, 2):
        xs = np.rint(x + (r + dr) * np.cos(th)).astype(int)
        ys = np.rint(y + (r + dr) * np.sin(th)).astype(int)
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        hit[ok] |= edges[ys[ok], xs[ok]] > 0
    return float(hit.mean())


def _row_from(circles, r0: float):
    """One circle per dial: same row, similar radius, non-overlapping along x."""
    keep = [c for c in circles if abs(c[2] - r0) <= 0.06 * r0 + 1.5]
    if not keep:
        return []
    row_y = float(np.median([c[1] for c in keep]))
    keep = sorted([c for c in keep if abs(c[1] - row_y) <= 0.08 * r0], key=lambda c: c[0])
    dials = []
    for c in keep:
        if not dials or c[0] - dials[-1][0] > 1.2 * r0:
            dials.append(list(c))
        else:
            dials[-1][0:3] = [(dials[-1][0] + c[0]) / 2, (dials[-1][1] + c[1]) / 2, (dials[-1][2] + c[2]) / 2]
    return dials


def _fill_pitch(dials, width: int):
    """Dials sit on an equal pitch. Fill a missing middle dial. Reject a missing end dial."""
    if len(dials) < 2:
        return dials
    pitch = float(np.min(np.diff([d[0] for d in dials])))
    out = [dials[0]]
    for d in dials[1:]:
        n_gap = int(round((d[0] - out[-1][0]) / pitch))
        for j in range(1, n_gap):
            prev = out[-1]
            out.append([prev[0] + pitch, prev[1], prev[2]])
        out.append(d)
    r = out[0][2]
    if out[0][0] - r > 0.7 * pitch or (width - out[-1][0] - r) > 0.7 * pitch:
        return None                                   # room for another dial at an end
    return out


def locate_dials(bgr: np.ndarray):
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 1.2)
    H, W = gray.shape
    edges = cv2.Canny(gray, 40, 110)
    cand = []
    for p2 in (40, 28):
        cs = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.0, minDist=10, param1=100, param2=p2,
                              minRadius=int(0.12 * H), maxRadius=int(0.45 * H))
        if cs is not None:
            cand.extend(cs[0].tolist())
    cand = [c for c in cand if _edge_support(edges, c[0], c[1], c[2]) >= 0.7]   # real rings are closed curves
    if not cand:
        return None
    # drop circles nested inside a larger one (digit ring, inner bezel edge): keep outermost only
    outer = []
    for c in sorted(cand, key=lambda c: -c[2]):
        if not any(math.hypot(c[0] - o[0], c[1] - o[1]) < 0.3 * o[2] and c[2] < o[2] for o in outer):
            outer.append(c)
    # candidate radii: one hypothesis per distinct radius bucket, scored by edge support
    best = None
    for r0 in sorted({round(c[2] / 3) * 3 for c in outer}, reverse=True):
        row = _row_from(outer, float(r0))
        if len(row) < MIN_DIALS:
            continue
        row = _fill_pitch(row, W)
        if not row or len(row) > MAX_DIALS:
            continue
        sup = float(np.mean([_edge_support(edges, d[0], d[1], d[2]) for d in row]))
        score = sup * min(len(row), 5)
        if best is None or score > best[0] + 1e-9:
            best = (score, row)
    return None if best is None else best[1]

def _face_colour(bgr, cx, cy, R) -> np.ndarray:
    yy, xx = np.mgrid[0:bgr.shape[0], 0:bgr.shape[1]]
    r = np.hypot(xx - cx, yy - cy)
    band = (r > 0.2 * R) & (r < 0.62 * R)
    return np.median(bgr[band].reshape(-1, 3), axis=0)


def _hub_centre(fg: np.ndarray, cx, cy, R):
    """Refine the pivot: the opened foreground near the centre is the hub disc."""
    k = int(2 * round(0.045 * R) + 1)
    op = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    yy, xx = np.mgrid[0:fg.shape[0], 0:fg.shape[1]]
    near = (np.hypot(xx - cx, yy - cy) < 0.2 * R) & (op > 0)
    if near.sum() < 20:
        return None
    return float(xx[near].mean()), float(yy[near].mean())


def measure_dial(bgr: np.ndarray, cx: float, cy: float, R: float):
    """Return (screen angle in degrees clockwise from 12, diagnostics) or (None, reason, diag)."""
    face = _face_colour(bgr, cx, cy, R)
    dist = np.linalg.norm(bgr.astype(np.float32) - face.astype(np.float32), axis=2)
    fg = (dist > FG_DIST).astype(np.uint8) * 255
    x0, y0 = cx, cy
    for _ in range(3):                      # Hough centre can be several px off; the hub disc is exact
        hub = _hub_centre(fg, cx, cy, R)
        if hub is None:
            break
        cx, cy = hub
    if math.hypot(cx - x0, cy - y0) > 0.3 * R:
        return None, "needle_not_found", {"why": "hub far from dial centre"}
    yy, xx = np.nonzero(fg)
    dx, dy = xx - cx, yy - cy
    r = np.hypot(dx, dy)
    sel = (r >= SCAN_LO * R) & (r <= SCAN_HI * R)
    if sel.sum() < 30:
        return None, "needle_not_found", {"pixels": int(sel.sum())}
    ang = (np.degrees(np.arctan2(dx[sel], -dy[sel])) + 360) % 360
    # longest-arm test: angular histogram of foreground mass between 0.35R and the band end
    far = r[sel] >= 0.35 * R
    hist, _ = np.histogram(ang[far], bins=360, range=(0, 360))
    hist = np.convolve(np.r_[hist[-3:], hist, hist[:3]], np.ones(5), mode="same")[3:-3]
    peak = int(np.argmax(hist))
    if hist[peak] < 6:
        return None, "needle_not_found", {"peak_mass": int(hist[peak])}
    theta0 = peak + 0.5
    # refine: centroid direction of foreground in a window around the coarse peak, band only
    dev = (ang - theta0 + 180) % 360 - 180
    win = np.abs(dev) < 20
    sx, sy = dx[sel][win], dy[sel][win]
    if len(sx) < 20:
        return None, "needle_not_found", {"window_pixels": int(len(sx))}
    theta = math.degrees(math.atan2(sx.mean(), -sy.mean())) % 360
    # competing structure: foreground mass in the band outside the needle window and tail window
    outside = (np.abs(dev) >= 25) & (np.abs(np.abs(dev) - 180) >= 25)
    other = int(outside.sum())
    main = int(win.sum())
    diag = {"main_pixels": main, "other_pixels": other, "centre": (cx, cy)}
    if other > 0.15 * main:
        return theta, "ambiguous_needle", diag
    opp = int((np.abs(np.abs(dev) - 180) < 20).sum())
    if opp > 0.6 * main:
        return theta, "ambiguous_needle", dict(diag, opposite_pixels=opp)
    return theta, "", diag


# ----------------------------------------------------------------- public API

def measure_pointers(bgr: np.ndarray) -> MeterReading:
    """Pixels -> measured pointer positions e_k (no decoding)."""
    dials = locate_dials(bgr)
    if dials is None or len(dials) < MIN_DIALS or len(dials) > MAX_DIALS:
        return MeterReading(False, "dials_not_found", diagnostics={"found": 0 if dials is None else len(dials)})
    n = len(dials)
    gaps = np.diff([d[0] for d in dials])
    if len(gaps) and (gaps.max() - gaps.min()) > 0.5 * dials[0][2]:
        return MeterReading(False, "dial_spacing_inconsistent", n_dials=n,
                            diagnostics={"gaps": [float(g) for g in gaps]})
    e, ang, reasons, diags = [None] * n, [None] * n, [], []
    for slot, (cx, cy, R) in enumerate(dials):        # slot 0 is leftmost -> k = n-1
        k = n - 1 - slot
        theta, why, dg = measure_dial(bgr, cx, cy, R)
        diags.append({"k": k, **dg})
        if theta is None:
            return MeterReading(False, why, n_dials=n, diagnostics={"dial_k": k, **dg})
        ang[k] = theta
        e[k] = angle_to_position(theta, k)
        if why:
            reasons.append((k, why))
    out = MeterReading(True, "", e=e, angles_deg=ang, n_dials=n, diagnostics={"dials": diags})
    if reasons:
        out.ok, out.reason = False, reasons[0][1]
        out.diagnostics["ambiguous_dials"] = [k for k, _ in reasons]
    return out


def _decode(m: MeterReading, mode: str) -> MeterReading:
    if not m.e:
        return m
    m.mode = mode
    if mode == "naive":
        m.digits = decode_naive(m.e)
        m.margins = [min(x % 1, 1 - x % 1) for x in m.e]
    elif mode == "carry_raw":
        m.digits = decode_carry_raw(m.e)
        m.margins = [min(m.e[0] % 1, 1 - m.e[0] % 1)] + \
                    [0.5 - abs(((m.e[k] - m.e[k - 1] / 10) % 10) - math.floor((m.e[k] - m.e[k - 1] / 10) % 10 + 0.5))
                     for k in range(1, len(m.e))]
    else:
        m.digits, m.margins = decode_carry(m.e)
    m.value = digits_to_value(m.digits)
    if m.ok and mode == "carry":
        if m.margins[0] < UNITS_MARGIN_MIN:
            m.ok, m.reason = False, "ambiguous_units_dial"
        elif any(x < DIAL_MARGIN_MIN for x in m.margins[1:]):
            m.ok, m.reason = False, "margin_too_small"
    return m


def read_meter(image: np.ndarray) -> MeterReading:
    """Carry-aware reader (resolved form). Pixels in, reading out."""
    return _decode(measure_pointers(image), "carry")


def read_meter_naive(image: np.ndarray) -> MeterReading:
    """Ablation: d_k = floor(e_k) per dial, no carry logic."""
    return _decode(measure_pointers(image), "naive")


def read_meter_all(image: np.ndarray) -> dict:
    """One measurement, three decoders. Same pixels, same pointer positions."""
    base = measure_pointers(image)
    import copy
    return {mode: _decode(copy.deepcopy(base), mode) for mode in ("carry", "carry_raw", "naive")}
