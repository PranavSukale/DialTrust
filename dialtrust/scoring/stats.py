from __future__ import annotations

import math

MIN_CELL_N = 10


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion. (0, 1) when n == 0."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def fmt_rate(k: int, n: int) -> str:
    """'k/n = 97.5% [95% CI lo-hi]', flagged when n is below MIN_CELL_N."""
    if n == 0:
        return "n/a (n=0)"
    lo, hi = wilson_ci(k, n)
    flag = f" (low n: {n} < {MIN_CELL_N})" if n < MIN_CELL_N else ""
    return f"{k}/{n} = {100 * k / n:.1f}% [{100 * lo:.1f}-{100 * hi:.1f}]{flag}"
