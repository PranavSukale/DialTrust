"""Error taxonomy. Applied after basic scoring to every incorrect answer.

Decision order (spec design.md §8):
  1. abstained          – no numeric reading returned
  2. unit_scale         – reading is correct but units or scale are misidentified
  3. order_of_magnitude – reading differs from truth by a factor close to a power of ten
  4. carry              – meter digit off by one on a dial whose lower dial was near a boundary
  5. rotation_direction – reading matches what a reversed-direction reader would give
  6. other              – none of the above

For correct answers the taxonomy class is "correct".
"""
from __future__ import annotations

import math

CARRY_BOUNDARY_TOL = 0.3   # lower dial e fraction within this of 0 or 1 → carry-sensitive
CARRY_DIGIT_MAX = 1        # carry errors are off by at most this many digits
OOM_RATIO_TOL = 0.08       # ratio / nearest-power must be within this fraction


def _nearest_pow10_ratio(ratio: float) -> float:
    if ratio <= 0:
        return float("inf")
    exp = round(math.log10(ratio))
    nearest = 10.0 ** exp
    return abs(ratio / nearest - 1.0)


def classify(row: dict, key: dict) -> str:
    """Return one taxonomy class for a single (question, answer) row."""
    score = row["score"]
    parsed = row["parsed"]
    qtype = row["type"]
    family = row["family"]

    if score["correct"]:
        return "correct"

    if not parsed["valid"] or parsed["reading"] is None:
        return "abstained"

    truth = float(key["truth_value"]) if family == "A" else float(key["answers"][qtype])
    reading = float(parsed["reading"])

    # 1. unit / scale mismatch: reading is in the right ballpark relative to a different scale unit
    if family == "A" and parsed["units"] is not None:
        if parsed["units"].strip().lower() not in (key["units"] or "").lower():
            return "unit_scale"

    # 2. order of magnitude
    if truth != 0 and reading != 0:
        ratio = abs(reading / truth)
        if ratio > 1.5 and _nearest_pow10_ratio(ratio) < OOM_RATIO_TOL:
            return "order_of_magnitude"

    # 3. carry error (meters Q1 / Q2 only)
    if family == "B" and qtype in ("Q1", "Q2"):
        e_true = key.get("e_true", [])
        boundary_dial = int(key.get("boundary_dial", -1))
        naive = key.get("naive_digits", [])
        d_true = key.get("d", [])
        if qtype == "Q2":
            q2_left = int(key["q2_dial_from_left"])
            n = int(key["n_dials"])
            k = n - q2_left
            if 0 <= k < len(d_true) and abs(int(reading) - d_true[k]) <= CARRY_DIGIT_MAX:
                lower_frac = e_true[k - 1] % 1 if k > 0 else 0.0
                if min(lower_frac, 1 - lower_frac) < CARRY_BOUNDARY_TOL:
                    return "carry"
        elif qtype == "Q1":
            # Q1: check if the error is explained by one digit's carry on any dial
            r_int = int(round(reading))
            t_int = int(truth)
            if r_int != t_int and len(d_true) == len(naive):
                read_digits = _decompose(r_int, len(d_true))
                for k in range(len(d_true)):
                    if read_digits[k] != d_true[k] and abs(read_digits[k] - d_true[k]) <= CARRY_DIGIT_MAX:
                        lower_frac = e_true[k - 1] % 1 if k > 0 else 0.0
                        if min(lower_frac, 1 - lower_frac) < CARRY_BOUNDARY_TOL:
                            return "carry"

    # 4. rotation direction (meter B Q1 / Q2)
    if family == "B":
        mirror = key.get("mirror_digits", [])
        d_true = key.get("d", [])
        if qtype == "Q2":
            q2_left = int(key["q2_dial_from_left"])
            n = int(key["n_dials"])
            k = n - q2_left
            if 0 <= k < len(mirror) and int(reading) == mirror[k] and mirror[k] != d_true[k]:
                return "rotation_direction"
        elif qtype == "Q1" and mirror:
            mirror_val = sum(mirror[k] * 10 ** k for k in range(len(mirror)))
            if abs(reading - mirror_val) < 0.5:
                return "rotation_direction"

    return "other"


def _decompose(value: int, n: int) -> list[int]:
    return [(value // 10 ** k) % 10 for k in range(n)]


CLASSES = ("correct", "abstained", "unit_scale", "order_of_magnitude", "carry", "rotation_direction", "other")
