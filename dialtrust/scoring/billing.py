"""Q3 billing task.

A synthetic slab tariff is generated from a seed (independent of any image seed).
Two meter images (previous and current) are paired; the model computes the bill.
The true bill is computed from the true readings. The model's bill is computed from
its Q1 answer on both images. Error = |model_bill - true_bill| in rupees and percent.

Tariff structure (seeded):
  - 3 or 4 slabs, units in kWh or m³
  - Each slab: up_to (cumulative units), rate_per_unit (rupees)
  - Fixed charge (rupees, added regardless of consumption)
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

TARIFF_SEED_BASE = 42_000     # offset so tariff seeds don't collide with image seeds


@dataclass
class Slab:
    up_to: float          # cumulative units (inf for the last slab)
    rate: float           # rupees per unit


@dataclass
class Tariff:
    units: str
    fixed: float          # rupees
    slabs: list[Slab]
    seed: int

    def compute(self, consumption: float) -> float:
        """Bill in rupees for a given consumption."""
        if consumption < 0:
            consumption = 0.0
        bill = self.fixed
        prev = 0.0
        for s in self.slabs:
            if consumption <= prev:
                break
            chunk = min(consumption, s.up_to) - prev
            bill += chunk * s.rate
            prev = s.up_to
            if s.up_to == float("inf"):
                break
        return round(bill, 2)

    def to_prompt_text(self) -> str:
        lines = [f"Units: {self.units}", f"Fixed charge: ₹{self.fixed:.2f}/billing period"]
        for i, s in enumerate(self.slabs):
            prev = self.slabs[i - 1].up_to if i > 0 else 0.0
            if s.up_to == float("inf"):
                lines.append(f"  Above {prev:.0f} units: ₹{s.rate:.2f}/unit")
            else:
                lines.append(f"  First {s.up_to:.0f} units (0–{s.up_to:.0f}): ₹{s.rate:.2f}/unit")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"units": self.units, "fixed": self.fixed, "seed": self.seed,
                "slabs": [{"up_to": s.up_to if s.up_to != float("inf") else None, "rate": s.rate}
                           for s in self.slabs]}


def sample_tariff(seed: int, units: str = "kWh") -> Tariff:
    rng = np.random.default_rng(np.random.SeedSequence([TARIFF_SEED_BASE, seed]))
    n_slabs = int(rng.integers(3, 5))
    fixed = round(float(rng.uniform(50, 150)), 2)
    boundaries = sorted(float(rng.uniform(50, 400)) * (i + 1) for i in range(n_slabs - 1))
    base_rate = float(rng.uniform(3.0, 6.0))
    slabs = []
    for i, b in enumerate(boundaries):
        slabs.append(Slab(up_to=round(b, 0), rate=round(base_rate + i * float(rng.uniform(0.5, 1.5)), 2)))
    slabs.append(Slab(up_to=float("inf"), rate=round(base_rate + n_slabs * float(rng.uniform(0.5, 1.5)), 2)))
    return Tariff(units, fixed, slabs, seed)


def build_q3_prompt(prev_path: str, curr_path: str, tariff: Tariff, prev_id: str, curr_id: str) -> dict:
    """Build the Q3 billing question dict. Two image paths, tariff in prompt, no answer."""
    prompt = (
        "These two images show the same utility meter at two different times.\n"
        f"Image 1 (previous reading): {prev_id}\n"
        f"Image 2 (current reading):  {curr_id}\n\n"
        "Tariff table:\n" + tariff.to_prompt_text() + "\n\n"
        "Q3: What is the electricity bill for the consumption between the two readings?\n"
        "Steps: (1) read each meter, (2) compute consumption = current − previous, "
        "(3) apply the tariff slab by slab, (4) add the fixed charge.\n"
        'Respond with JSON only: {"reading": <bill in rupees as a number>, '
        '"units": "INR", "confidence": <0 to 1>}.'
    )
    return {"type": "Q3", "image_paths": [prev_path, curr_path],
            "prompt": prompt, "tariff": tariff.to_dict(),
            "prev_image_id": prev_id, "curr_image_id": curr_id}


def score_q3(true_prev: float, true_curr: float, model_prev: float | None,
             model_curr: float | None, tariff: Tariff) -> dict:
    """Score a Q3 billing answer. model_prev/curr are the model's Q1 readings for each image."""
    consumption_true = max(0.0, true_curr - true_prev)
    bill_true = tariff.compute(consumption_true)
    if model_prev is None or model_curr is None:
        return {"bill_true": bill_true, "bill_model": None, "error_rupees": None,
                "error_pct": None, "consumption_true": consumption_true,
                "consumption_model": None, "correct": False, "reason": "abstained"}
    consumption_model = max(0.0, model_curr - model_prev)
    bill_model = tariff.compute(consumption_model)
    err_rupees = abs(bill_model - bill_true)
    err_pct = 100.0 * err_rupees / bill_true if bill_true > 0 else (0.0 if err_rupees == 0 else float("inf"))
    return {"bill_true": bill_true, "bill_model": round(bill_model, 2),
            "error_rupees": round(err_rupees, 2), "error_pct": round(err_pct, 2),
            "consumption_true": consumption_true, "consumption_model": consumption_model,
            "correct": err_rupees < 0.01, "reason": ""}


def pair_meters_for_billing(keys: list[dict], seed: int, n_pairs: int = 10) -> list[dict]:
    """Pair accepted meter images by units and n_dials for the billing task.

    Returns list of dicts with prev_key, curr_key, tariff, q3_prompt.
    Pairs are formed so current > previous and within the same unit family.
    """
    rng = np.random.default_rng(np.random.SeedSequence([TARIFF_SEED_BASE + 1, seed]))
    meters = [k for k in keys if k.get("family") == "B" and k.get("R") is not None]
    by_unit = {}
    for k in meters:
        by_unit.setdefault(k["units"], []).append(k)
    pairs = []
    attempts = 0
    while len(pairs) < n_pairs and attempts < 500:
        attempts += 1
        unit = str(rng.choice(list(by_unit.keys())))
        pool = by_unit[unit]
        if len(pool) < 2:
            continue
        i, j = rng.choice(len(pool), 2, replace=False)
        a, b = pool[int(i)], pool[int(j)]
        prev_k, curr_k = (a, b) if a["R"] <= b["R"] else (b, a)
        if curr_k["R"] == prev_k["R"]:
            continue
        tariff_seed = int(rng.integers(0, 10000))
        tariff = sample_tariff(tariff_seed, unit)
        q3 = build_q3_prompt(prev_k.get("image_path", prev_k["image_id"] + ".png"),
                             curr_k.get("image_path", curr_k["image_id"] + ".png"),
                              tariff, prev_k["image_id"], curr_k["image_id"])
        pairs.append({"prev_key": prev_k, "curr_key": curr_k, "tariff": tariff, "q3": q3,
                      "true_consumption": curr_k["R"] - prev_k["R"],
                      "true_bill": tariff.compute(curr_k["R"] - prev_k["R"])})
    return pairs
