"""The eighth factor, needle_near_boundary. It changes parameters, not pixels.

Meters: one dial's gear-lag offset delta_k is changed so its pointer sits at a chosen distance from a
digit boundary (level 1: 0.20, level 2: 0.08, level 3: crossed by 0.08). The true value V is unchanged.
Gauges: the value moves toward a scale end (level 1: third-nearest tick to the end, level 3: nearest).
The truth changes, so a gauge twin is paired with its base by style and layout, not by answer.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from ..renderer.meter import DELTA_LIMIT, MeterParams, check_determinacy, positions
from ..renderer.params import GaugeParams
from .ops import BOUNDARY_DIST, Indeterminate

SCALE_END_MARGIN = 0.0155      # a hair inside the verifier's at_scale_limit rule (0.015)


def meter_boundary_twin(p: MeterParams, level: int) -> tuple[MeterParams, dict]:
    pos = positions(p.vq, p.n_dials)
    limit = DELTA_LIMIT["carry_boundary"]

    def needed(k: int, dist: float) -> tuple[float, float]:
        pk = pos[k]
        b = float(round(pk))
        a = pk - b
        sgn = 1.0 if a > 0 else -1.0
        target = b + sgn * dist if dist > 0 else b - sgn * abs(dist)
        return target - pk, a

    # choose the dial by the hardest level (3) so all three levels use the same dial
    best = None
    for k in range(1, p.n_dials):
        dl, a = needed(k, BOUNDARY_DIST[2])
        if abs(dl) <= limit and (best is None or abs(dl) < best[0]):
            best = (abs(dl), k)
    if best is None:
        raise Indeterminate("no_eligible_dial")
    k = best[1]
    delta, a = needed(k, BOUNDARY_DIST[level - 1])
    deltas = list(p.deltas)
    deltas[k] = round(delta, 4)
    q = dataclasses.replace(p, deltas=tuple(deltas), boundary_dial=k)
    reason = check_determinacy(q.vq, deltas, "carry_boundary")
    if reason:
        raise Indeterminate(reason)
    return q, {"dial_k": k, "target_distance_to_boundary": BOUNDARY_DIST[level - 1],
               "new_delta": deltas[k], "old_delta": p.deltas[k], "base_distance_to_boundary": round(abs(a), 4)}


def gauge_value_ladder(p: GaugeParams) -> list[tuple[float, float]]:
    """All valid truth values with their scale fraction, inside the scale-limit margin."""
    if p.scale_type == "log":
        vals = [round(m * p.vmin * 10 ** k, 9) for k in range(p.decades) for m in range(1, 10)]
    else:
        total = p.major_div * p.minor_div
        vals = [round(p.vmin + i * (p.vmax - p.vmin) / total, 9) for i in range(total + 1)]
    out = [(p.fraction(v), v) for v in vals]
    return [(f, v) for f, v in out if SCALE_END_MARGIN <= f <= 1 - SCALE_END_MARGIN]


def gauge_boundary_twin(p: GaugeParams, level: int, rng: np.random.Generator) -> tuple[GaugeParams, dict]:
    lad = gauge_value_ladder(p)
    low = bool(rng.random() < 0.5)
    ordered = sorted((x for x in lad if x[1] != p.value), key=lambda x: x[0] if low else 1 - x[0])
    if len(ordered) < 3:
        raise Indeterminate("ladder_too_short")
    f, v = ordered[(2, 1, 0)[level - 1]]
    return dataclasses.replace(p, value=v), {"end": "low" if low else "high", "new_fraction": round(f, 4),
                                             "distance_to_end": round(min(f, 1 - f), 4), "old_value": p.value}
