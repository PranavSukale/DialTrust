"""Verifier-side scale mapping. Written independently of the renderer."""
from __future__ import annotations

import math

# Agreement tolerance in fraction-of-scale units (about 2.2 degrees of a 270-degree sweep).
TOLERANCE_F = 0.008
# Needle this close to either end of the scale is resting on the stop: not determinate.
LIMIT_MARGIN_F = 0.015


def value_to_fraction(value: float, spec: dict) -> float:
    lo, hi = float(spec["vmin"]), float(spec["vmax"])
    if spec["scale_type"] == "log":
        return (math.log(value) - math.log(lo)) / (math.log(hi) - math.log(lo))
    return (value - lo) / (hi - lo)


def fraction_to_value(f: float, spec: dict) -> float:
    lo, hi = float(spec["vmin"]), float(spec["vmax"])
    if spec["scale_type"] == "log":
        return math.exp(math.log(lo) + f * (math.log(hi) - math.log(lo)))
    return lo + f * (hi - lo)


def agrees(true_value: float, read_value: float, spec: dict) -> tuple[bool, float]:
    d = abs(value_to_fraction(read_value, spec) - value_to_fraction(true_value, spec))
    return d <= TOLERANCE_F, d
