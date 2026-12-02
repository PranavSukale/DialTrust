"""Family B renderer: multi-dial cumulative meter. See docs/meter_spec.md.

All digit arithmetic uses the integer `vq` (V in units of 1e-4) so that d_k and p_k are exact.
"""
from __future__ import annotations

import hashlib
import math
import struct
import zlib
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

SCALE = 10_000          # vq = V * SCALE
SS = 3                  # supersampling factor
UNITS_MARGIN_MIN = 0.12
DIAL_MARGIN_MIN = 0.15
DELTA_LIMIT = {"normal": 0.10, "carry_boundary": 0.30}
UNITS = ("kWh", "m3")
FONTS = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_TRIPLEX,
         cv2.FONT_HERSHEY_COMPLEX)

LIGHT_FACES = [(250, 250, 250), (235, 245, 250), (225, 240, 245), (240, 238, 228), (232, 232, 238)]
DARK_FACES = [(30, 30, 30), (60, 40, 25), (45, 45, 50), (25, 45, 30)]
CASINGS = [(150, 150, 150), (170, 185, 195), (190, 200, 185), (205, 205, 205), (160, 175, 210),
           (120, 125, 130), (60, 60, 65)]
NEEDLES_ON_LIGHT = [(30, 30, 205), (20, 20, 20), (150, 60, 20), (20, 110, 240), (40, 110, 30)]
NEEDLES_ON_DARK = [(240, 240, 240), (40, 220, 240), (30, 140, 250), (110, 110, 255), (110, 230, 110)]


# ---------------------------------------------------------------- spec math

def direction(k: int) -> int:
    """+1 clockwise, -1 counter-clockwise. Dial 0 (rightmost) is clockwise."""
    return 1 if k % 2 == 0 else -1


def true_digits(vq: int, n: int) -> list[int]:
    return [(vq // 10 ** (k + 4)) % 10 for k in range(n)]


def positions(vq: int, n: int) -> list[float]:
    """p_k = (V / 10^k) mod 10, computed from exact integers."""
    return [(vq % 10 ** (k + 5)) / 10 ** (k + 4) for k in range(n)]


def observed_positions(vq: int, deltas: list[float]) -> list[float]:
    n = len(deltas)
    return [(p + deltas[k]) % 10 for k, p in enumerate(positions(vq, n))]


def angle_of(e: float, k: int) -> float:
    """Screen angle (deg, clockwise from 12 o'clock) of a pointer at position e on dial k."""
    return (direction(k) * 36.0 * e) % 360.0


def naive_digits(e: list[float]) -> list[int]:
    return [int(math.floor(x)) % 10 for x in e]


def mirror_digits(vq: int, e: list[float]) -> list[int]:
    d = true_digits(vq, len(e))
    return [d[k] if direction(k) == 1 else int(math.floor((10 - e[k]) % 10)) % 10 for k in range(len(e))]


def margins(vq: int, deltas: list[float]) -> list[float]:
    """Decision margins from the spec, computed from true state (dial 0: distance to integer)."""
    n = len(deltas)
    e = observed_positions(vq, deltas)
    out = [min(e[0] % 1, 1 - e[0] % 1)]
    q = e[0]
    d0 = int(math.floor(e[0]))
    for k in range(1, n):
        x = (e[k] - q / 10) % 10
        r = math.floor(x + 0.5)
        out.append(0.5 - abs(x - r))
        q = (r % 10) + q / 10
    return out


def check_determinacy(vq: int, deltas: list[float], slice_name: str) -> str | None:
    """Return a rejection reason or None. Order follows the spec."""
    if any(abs(d) > DELTA_LIMIT[slice_name] + 1e-12 for d in deltas):
        return "delta_out_of_range"
    m = margins(vq, deltas)
    if m[0] < UNITS_MARGIN_MIN:
        return "ambiguous_units_dial"
    if any(x < DIAL_MARGIN_MIN for x in m[1:]):
        return "margin_too_small"
    return None


# ---------------------------------------------------------------- parameters

@dataclass(frozen=True)
class MeterParams:
    vq: int
    n_dials: int
    deltas: tuple
    slice: str
    units: str
    style_seed: int
    seed: int
    boundary_dial: int = -1
    boundary_side: str = ""

    @property
    def V(self) -> float:
        return self.vq / SCALE

    @property
    def R(self) -> int:
        return self.vq // SCALE

    def to_dict(self) -> dict:
        d = asdict(self)
        d["deltas"] = list(self.deltas)
        d["V"] = self.V
        return d


def candidate_id(seed: int, index: int) -> str:
    return hashlib.sha256(f"dialtrust-meter|{seed}|{index}".encode()).hexdigest()[:16]


def slice_for(index: int, boundary_share: float) -> str:
    """Deterministic stratified assignment: exactly floor(n * share) boundary items per n."""
    return "carry_boundary" if math.floor((index + 1) * boundary_share) > math.floor(index * boundary_share) \
        else "normal"


def sample_meter_params(seed: int, index: int, boundary_share: float) -> MeterParams:
    ss = np.random.SeedSequence([seed, index, 1])
    rng = np.random.default_rng(ss)
    n = int(rng.choice([4, 5]))
    units = UNITS[int(rng.integers(len(UNITS)))]
    style_seed = int(rng.integers(0, 2 ** 31 - 1))
    sl = slice_for(index, boundary_share)
    deltas = [0.0] + [round(float(rng.uniform(-0.10, 0.10)), 4) for _ in range(n - 1)]
    if sl == "normal":
        vq = int(rng.integers(0, 10 ** (n + 4)))
        return MeterParams(vq, n, tuple(deltas), sl, units, style_seed, seed)

    kstar = int(rng.integers(1, n))
    side = "past" if rng.random() < 0.5 else "before"
    frac4 = int(rng.integers(0, SCALE))              # fractional part, 4 decimals
    d0 = int(rng.integers(0, 10)) if kstar >= 2 else (0 if side == "past" else 9)
    fill = 0 if side == "past" else 9
    low = [d0] + [fill] * (kstar - 1)                # digits d_0 .. d_{kstar-1}
    high = [int(rng.integers(0, 10)) for _ in range(n - kstar)]   # d_kstar .. d_{n-1}
    digits = low + high
    vq = frac4 + sum(dd * 10 ** (k + 4) for k, dd in enumerate(digits))
    q = (vq % 10 ** (kstar + 4)) / 10 ** (kstar + 4)  # lower part as fraction of one dial-k step
    u = float(rng.uniform(0.04, 0.12))
    deltas[kstar] = round(-(q + u) if side == "past" else (1 - q) + u, 4)
    return MeterParams(vq, n, tuple(deltas), sl, units, style_seed, seed, kstar, side)


# ---------------------------------------------------------------- PNG hygiene

CRITICAL = {b"IHDR", b"PLTE", b"IDAT", b"IEND"}


def strip_png_metadata(png: bytes) -> bytes:
    """Keep only critical chunks, so no tEXt/iTXt/zTXt/time/gamma metadata survives."""
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    out, i = [png[:8]], 8
    while i < len(png):
        ln = struct.unpack(">I", png[i:i + 4])[0]
        typ = png[i + 4:i + 8]
        if typ in CRITICAL:
            out.append(png[i:i + 12 + ln])
        i += 12 + ln
    return b"".join(out)


def png_chunk_types(png: bytes) -> list[bytes]:
    i, out = 8, []
    while i < len(png):
        ln = struct.unpack(">I", png[i:i + 4])[0]
        out.append(png[i + 4:i + 8])
        i += 12 + ln
    return out


def encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    assert ok
    return strip_png_metadata(buf.tobytes())


# ---------------------------------------------------------------- drawing

def _pt(x, y):
    return int(round(x)), int(round(y))


def _polar(cx, cy, r, theta_deg):
    t = math.radians(theta_deg)
    return cx + r * math.sin(t), cy - r * math.cos(t)


def _style(rng: np.random.Generator) -> dict:
    dark_face = rng.random() < 0.25
    face = (DARK_FACES if dark_face else LIGHT_FACES)[int(rng.integers(4 if dark_face else 5))]
    ink = (235, 235, 235) if dark_face else (25, 25, 25)
    needle = (NEEDLES_ON_DARK if dark_face else NEEDLES_ON_LIGHT)[int(rng.integers(5))]
    casing = CASINGS[int(rng.integers(len(CASINGS)))]
    lum = 0.114 * casing[0] + 0.587 * casing[1] + 0.299 * casing[2]
    return {
        "dark_face": dark_face, "face": face, "ink": ink, "needle": needle, "casing": casing,
        "ring": (25, 25, 25) if lum > 110 else (225, 225, 225),
        "font": FONTS[int(rng.integers(len(FONTS)))],
        "needle_style": ["tapered", "arrow", "stick"][int(rng.integers(3))],
        "subticks": int(rng.choice([0, 1, 4])),
        "R": int(rng.integers(88, 105)),
        "gap": int(rng.integers(8, 37)),
        "margin": int(rng.integers(24, 41)),
        "tip": float(rng.uniform(0.56, 0.62)),
        "tail": float(rng.uniform(0.12, 0.19)),
        "hub": float(rng.uniform(0.075, 0.105)),
        "width": float(rng.uniform(0.030, 0.050)),
        "light_dir": float(rng.uniform(-1, 1)), "light_amp": float(rng.uniform(0.0, 0.07)),
    }


def _draw_needle(c, cx, cy, R, theta, st):
    col = st["needle"]
    ux, uy = math.sin(math.radians(theta)), -math.cos(math.radians(theta))
    nx, ny = -uy, ux
    tip, tail = st["tip"] * R, st["tail"] * R
    w = st["width"] * R
    T = lambda s, lat: _pt(cx + ux * s + nx * lat, cy + uy * s + ny * lat)  # noqa: E731
    if st["needle_style"] == "tapered":
        pts = [T(tip, 0), T(0, w), T(-tail, w * 0.8), T(-tail, -w * 0.8), T(0, -w)]
    elif st["needle_style"] == "arrow":
        hw = w * 2.4
        pts = [T(tip, 0), T(tip - 0.16 * R, hw), T(tip - 0.16 * R, w * 0.55), T(-tail, w * 0.55),
               T(-tail, -w * 0.55), T(tip - 0.16 * R, -w * 0.55), T(tip - 0.16 * R, -hw)]
    else:  # stick
        pts = [T(tip, w * 0.45), T(-tail, w * 0.45), T(-tail, -w * 0.45), T(tip, -w * 0.45)]
    cv2.fillPoly(c, [np.array(pts, np.int32)], col, cv2.LINE_AA)
    cv2.circle(c, _pt(cx, cy), int(st["hub"] * R), col, -1, cv2.LINE_AA)


def _draw_dial(c, cx, cy, R, k, theta_deg, st):
    ring_w = max(2, int(0.055 * R))
    cv2.circle(c, _pt(cx, cy), R, st["ring"], -1, cv2.LINE_AA)
    cv2.circle(c, _pt(cx, cy), R - ring_w, st["face"], -1, cv2.LINE_AA)
    sign = direction(k)
    steps = 10 * (st["subticks"] + 1)
    for i in range(steps):
        major = i % (st["subticks"] + 1) == 0
        a = sign * 360.0 * i / steps
        r_in = 0.86 * R if major else 0.91 * R
        cv2.line(c, _pt(*_polar(cx, cy, r_in, a)), _pt(*_polar(cx, cy, 0.94 * R, a)), st["ink"],
                 max(1, int(0.022 * R)) if major else max(1, int(0.012 * R)), cv2.LINE_AA)
    fs = 0.0068 * R
    th = max(1, int(0.016 * R))
    for n in range(10):
        a = sign * 36.0 * n
        x, y = _polar(cx, cy, 0.76 * R, a)
        (w, h), _ = cv2.getTextSize(str(n), st["font"], fs, th)
        cv2.putText(c, str(n), (int(round(x - w / 2)), int(round(y + h / 2))), st["font"], fs, st["ink"],
                    th, cv2.LINE_AA)
    _draw_needle(c, cx, cy, R, theta_deg, st)


def render_meter(p: MeterParams) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([p.style_seed, 17]))
    st = _style(rng)
    R, n = st["R"] * SS, p.n_dials
    gap, mg = st["gap"] * SS, st["margin"] * SS
    header = 48 * SS
    W = 2 * mg + n * 2 * R + (n - 1) * gap
    H = header + 2 * R + 2 * mg
    c = np.empty((H, W, 3), np.uint8)
    c[:] = st["casing"]
    cy = header + mg + R
    e = observed_positions(p.vq, list(p.deltas))
    for slot in range(n):                      # slot 0 is the leftmost dial
        k = n - 1 - slot
        cx = mg + R + slot * (2 * R + gap)
        _draw_dial(c, cx, cy, R, k, angle_of(e[k], k), st)
    (w, h), _ = cv2.getTextSize(p.units, st["font"], 0.9 * SS, 2 * SS)
    cv2.putText(c, p.units, (int(W / 2 - w / 2), int(header / 2 + h / 2)), st["font"], 0.9 * SS,
                st["ring"], 2 * SS, cv2.LINE_AA)
    img = cv2.resize(c, (W // SS, H // SS), interpolation=cv2.INTER_AREA).astype(np.float32)
    h2, w2 = img.shape[:2]
    xx = np.linspace(-1, 1, w2, dtype=np.float32)[None, :, None]
    img *= 1.0 + st["light_amp"] * st["light_dir"] * xx
    return np.clip(img, 0, 255).astype(np.uint8)


def meter_layout(p: MeterParams) -> dict:
    """Pixel geometry of the rendered image (output coordinates). Mirrors render_meter exactly.

    Used by the perturbation engine to place occluders and protect dials. Not used by the verifier.
    """
    rng = np.random.default_rng(np.random.SeedSequence([p.style_seed, 17]))
    st = _style(rng)
    R, n, gap, mg, header = st["R"], p.n_dials, st["gap"], st["margin"], 48
    W = 2 * mg + n * 2 * R + (n - 1) * gap
    H = header + 2 * R + 2 * mg
    cy = header + mg + R
    e = observed_positions(p.vq, list(p.deltas))
    dials = []
    for slot in range(n):
        k = n - 1 - slot
        dials.append({"k": k, "cx": float(mg + R + slot * (2 * R + gap)), "cy": float(cy), "R": float(R),
                      "theta": angle_of(e[k], k), "tip": st["tip"] * R, "tail": st["tail"] * R,
                      "needle_w": st["width"] * R, "hub_r": st["hub"] * R, "needle_bgr": st["needle"]})
    (tw, th_), _ = cv2.getTextSize(p.units, st["font"], 0.9 * SS, 2 * SS)
    tw, th_ = tw / SS, th_ / SS
    bbox = (W / 2 - tw / 2 - 6, header / 2 - th_ / 2 - 8, W / 2 + tw / 2 + 6, header / 2 + th_ / 2 + 8)
    return {"size": (W, H), "dials": dials, "protect_boxes": [bbox]}
