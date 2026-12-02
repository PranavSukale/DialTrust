"""Confidence calibration: bins of confidence vs fraction of correct answers.

Also computes the share of high-confidence answers that are wrong (the most dangerous failure mode).
"""
from __future__ import annotations

import math

N_BINS = 5
HIGH_CONF = 0.8   # answers with confidence >= this are "high-confidence"


def calibration_bins(rows: list[dict]) -> list[dict]:
    """Return N_BINS calibration bins.  Each bin has: lo, hi, n, correct, accuracy, mean_conf."""
    edges = [i / N_BINS for i in range(N_BINS + 1)]
    bins = []
    for i in range(N_BINS):
        lo, hi = edges[i], edges[i + 1]
        cell = [r for r in rows if r["parsed"]["confidence"] is not None
                and lo <= r["parsed"]["confidence"] < hi + (0.001 if i == N_BINS - 1 else 0)]
        n = len(cell)
        k = sum(r["score"]["correct"] for r in cell)
        mc = sum(r["parsed"]["confidence"] for r in cell) / max(1, n)
        bins.append({"bin": i, "lo": lo, "hi": hi, "n": n, "correct": k,
                     "accuracy": k / n if n else None, "mean_conf": round(mc, 4)})
    return bins


def ece(bins: list[dict]) -> float:
    """Expected Calibration Error (weighted average |accuracy - mean_conf|)."""
    total = sum(b["n"] for b in bins)
    if total == 0:
        return float("nan")
    return sum(b["n"] * abs((b["accuracy"] or 0) - b["mean_conf"]) for b in bins) / total


def high_conf_wrong(rows: list[dict]) -> dict:
    """Share of high-confidence (>= HIGH_CONF) answers that are wrong."""
    hc = [r for r in rows if (r["parsed"]["confidence"] or 0) >= HIGH_CONF]
    wrong = [r for r in hc if not r["score"]["correct"]]
    return {"n_high_conf": len(hc), "n_high_conf_wrong": len(wrong),
            "rate_high_conf_wrong": len(wrong) / len(hc) if hc else None,
            "threshold": HIGH_CONF}
