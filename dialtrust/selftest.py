"""Harness self-test. Runs before any real model is graded and fails loudly.

Checks:
  oracle_perfect       oracle reads the key and must score exactly 100%, with 100% valid JSON
  anti_oracle_zero     an always-wrong model must score exactly 0% (the scorer gives no free credit)
  random_near_chance   random must not exceed its analytic chance rate by more than 4 standard deviations
  classical_cv_floor   the classical reader must reach CV_FLOOR on the clean (unperturbed) items
  dataset_size         at least min_items questions, so the checks above mean something
  image_hashes         every image file matches the SHA-256 recorded for it
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

from .harness import Item, answer_items
from .models.baselines import AntiOracleModel, ClassicalCVModel, OracleModel, RandomModel
from .scoring.basic import chance_probability

CV_FLOOR = 0.95
RANDOM_SIGMAS = 4.0


@dataclass
class Check:
    name: str
    passed: bool
    detail: str
    data: dict = field(default_factory=dict)

    def to_dict(self):
        return {"name": self.name, "passed": self.passed, "detail": self.detail, "data": self.data}


class SelfTestFailure(RuntimeError):
    def __init__(self, checks):
        self.checks = checks
        bad = [c for c in checks if not c.passed]
        super().__init__("HARNESS SELF-TEST FAILED. No model was graded.\n" +
                         "\n".join(f"  FAIL {c.name}: {c.detail}" for c in bad))


def _acc(rows):
    return sum(r["score"]["correct"] for r in rows) / len(rows) if rows else float("nan")


def run_self_test(items: list[Item], min_items: int = 50, cv_floor: float = CV_FLOOR, min_clean: int = 10,
                  oracle=None, anti=None, rnd=None, cv=None) -> list[Check]:
    oracle, anti, rnd, cv = oracle or OracleModel(), anti or AntiOracleModel(), rnd or RandomModel(), cv or ClassicalCVModel()
    n = len(items)
    checks = [Check("dataset_size", n >= min_items, f"{n} questions (need >= {min_items})", {"n": n})]

    bad = []
    for it in items:
        want = (it.manifest or {}).get("sha256") or it.key.get("image_sha256")
        if want and hashlib.sha256(open(it.image_paths[0], "rb").read()).hexdigest() != want:
            bad.append(it.qid)
    checks.append(Check("image_hashes", not bad, "all image hashes match" if not bad else f"{len(bad)} mismatches: {bad[:3]}",
                        {"mismatches": len(bad)}))

    r = answer_items(oracle, items)
    valid = sum(x["parsed"]["valid"] for x in r) / max(1, len(r))
    checks.append(Check("oracle_perfect", _acc(r) == 1.0 and valid == 1.0,
                        f"oracle accuracy {_acc(r):.4f}, valid JSON {valid:.4f} (need 1.0 and 1.0)",
                        {"accuracy": _acc(r), "valid": valid}))

    r = answer_items(anti, items)
    checks.append(Check("anti_oracle_zero", _acc(r) == 0.0, f"always-wrong model accuracy {_acc(r):.4f} (need 0.0)",
                        {"accuracy": _acc(r)}))

    r = answer_items(rnd, items)
    p = [chance_probability(it.key, it.qtype) for it in items]
    pbar = sum(p) / max(1, n)
    sigma = math.sqrt(sum(x * (1 - x) for x in p)) / max(1, n)
    limit = pbar + RANDOM_SIGMAS * sigma + 1.0 / max(1, n)
    acc = _acc(r)
    checks.append(Check("random_near_chance", acc <= limit,
                        f"random accuracy {acc:.4f}; analytic chance {pbar:.4f}; limit {limit:.4f} "
                        f"(chance + {RANDOM_SIGMAS:g} sd + 1/n)", {"accuracy": acc, "chance": pbar, "limit": limit}))

    clean_idx = [i for i, it in enumerate(items) if it.factor in (None, "none")]
    clean = [items[i] for i in clean_idx]
    r = answer_items(cv, clean)
    ok = len(clean) >= min_clean and _acc(r) >= cv_floor
    checks.append(Check("classical_cv_floor", ok,
                        f"classical CV accuracy {_acc(r):.4f} on {len(clean)} clean questions (need >= {cv_floor}, n >= {min_clean})",
                        {"accuracy": _acc(r), "n": len(clean)}))
    return checks


def assert_self_test(checks: list[Check]) -> None:
    if not all(c.passed for c in checks):
        raise SelfTestFailure(checks)
