"""Correctness rules and the analytic chance rate. Phase 4 adds taxonomy, calibration and billing on top.

Gauge Q1: correct when the reading is within GAUGE_TOL_FRAC of the scale span (log scales: of the log span).
Meter Q1 and Q2: correct only on an exact integer match.
"""
from __future__ import annotations

import math

from ..models.base import Parsed

GAUGE_TOL_FRAC = 0.02


def family_of(key: dict) -> str:
    return key.get("family") or ("B" if "n_dials" in key else "A")


def gauge_spec(key: dict) -> dict:
    p = key["params"]
    return {"scale_type": p["scale_type"], "vmin": float(p["vmin"]), "vmax": float(p["vmax"])}


def to_fraction(value: float, spec: dict) -> float | None:
    if not math.isfinite(value):
        return None
    lo, hi = spec["vmin"], spec["vmax"]
    if spec["scale_type"] == "log":
        if value <= 0:
            return None
        return (math.log(value) - math.log(lo)) / (math.log(hi) - math.log(lo))
    return (value - lo) / (hi - lo)


def from_fraction(f: float, spec: dict) -> float:
    lo, hi = spec["vmin"], spec["vmax"]
    if spec["scale_type"] == "log":
        return lo * (hi / lo) ** f
    return lo + f * (hi - lo)


def truth_of(key: dict, qtype: str) -> float:
    return float(key["truth_value"]) if (family_of(key) == "A") else float(key["answers"][qtype])


def score_item(key: dict, qtype: str, parsed: Parsed) -> dict:
    out = {"correct": False, "exact": False, "abs_error": None, "frac_error": None, "reason": ""}
    if not parsed.valid or parsed.reading is None:
        out["reason"] = "abstained" if parsed.error == "reading_not_numeric" else "invalid_response"
        return out
    truth = truth_of(key, qtype)
    out["abs_error"] = abs(parsed.reading - truth)
    if family_of(key) == "A":
        spec = gauge_spec(key)
        fr, ft = to_fraction(parsed.reading, spec), to_fraction(truth, spec)
        if fr is None:
            out["reason"] = "reading_outside_domain"
            return out
        out["frac_error"] = abs(fr - ft)
        out["exact"] = out["abs_error"] <= 1e-6 * max(1.0, abs(truth))
        out["correct"] = out["frac_error"] <= GAUGE_TOL_FRAC
    else:
        out["exact"] = out["correct"] = parsed.reading == truth
    return out


def chance_probability(key: dict, qtype: str) -> float:
    """P(correct) for a uniform guess over the answer space (the space the random baseline draws from)."""
    if family_of(key) == "A":
        spec = gauge_spec(key)
        f = to_fraction(truth_of(key, qtype), spec)
        return min(1.0, f + GAUGE_TOL_FRAC) - max(0.0, f - GAUGE_TOL_FRAC)
    if qtype == "Q2":
        return 0.1
    return 1.0 / 10 ** int(key["n_dials"])
