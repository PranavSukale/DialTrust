"""Family B pipeline: sample -> determinacy -> render -> verify (pixels only) -> gate -> files.

This is one of the two places that see both renderer and verifier (the other is pipeline.py).
The verifier is always run on the decoded bytes of the PNG that is written to disk.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .questions.meter_questions import build_questions
from .renderer.meter import (MeterParams, candidate_id, check_determinacy, encode_png, mirror_digits,
                             naive_digits, observed_positions, render_meter, sample_meter_params,
                             true_digits)
from .verifier.meter_reader import read_meter_all

DEV_SEEDS = range(100, 1000)
HELDOUT_SEEDS = range(7000, 8000)
ANGLE_CAUSE_DEG = 3.0


def split_of(seed: int) -> str:
    return "dev" if seed in DEV_SEEDS else "heldout" if seed in HELDOUT_SEEDS else "scratch"


def write_jsonl(path: Path, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def angle_errors_deg(e_meas: list, e_true: list) -> list:
    """Per-dial pointer angle error in degrees (one digit step = 36 degrees)."""
    return [abs((m - t + 5) % 10 - 5) * 36.0 for m, t in zip(e_meas, e_true)]


def _reading_row(r) -> dict:
    return {"ok": r.ok, "reason": r.reason, "digits": r.digits, "value": r.value,
            "margins": [round(x, 4) for x in r.margins]}


def classify_disagreement(n_true: int, meas_n: int, errs: list) -> str:
    if meas_n != n_true:
        return "dial_count_mismatch"
    if errs and max(errs) > ANGLE_CAUSE_DEG:
        return "needle_angle_error"
    return "decoding_rule"


def generate_meters(n: int, boundary_share: float, seed: int, out: Path) -> dict:
    out = Path(out)
    for sub in ("images", "rejected"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    audit, key_rows, q_rows, ledger = [], [], [], []

    for i in range(n):
        p: MeterParams = sample_meter_params(seed, i, boundary_share)
        cid = candidate_id(seed, i)
        deltas = list(p.deltas)
        digits = true_digits(p.vq, p.n_dials)
        e_true = observed_positions(p.vq, deltas)
        png = encode_png(render_meter(p))
        sha = hashlib.sha256(png).hexdigest()
        row = {"candidate_id": cid, "index": i, "slice": p.slice, "n_dials": p.n_dials, "units": p.units,
               "truth_R": p.R, "truth_digits": digits, "e_true": [round(x, 6) for x in e_true],
               "boundary_dial": p.boundary_dial, "boundary_side": p.boundary_side,
               "image_sha256": sha, "stage1_reason": check_determinacy(p.vq, deltas, p.slice),
               "verifier": None, "angle_err_deg": None, "reason": "", "status": "accepted", "cause": ""}

        if row["stage1_reason"]:
            row["status"], row["reason"] = "rejected", row["stage1_reason"]
        else:
            img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
            rd = read_meter_all(img)
            c = rd["carry"]
            row["verifier"] = {m: _reading_row(r) for m, r in rd.items()}
            row["verifier"]["n_dials_found"] = c.n_dials
            row["verifier"]["detect_reason"] = c.reason if not c.e else ""
            if c.e and len(c.e) == p.n_dials:
                errs = angle_errors_deg(c.e, e_true)
                row["angle_err_deg"] = [round(x, 4) for x in errs]
            if not c.e:
                row["status"], row["reason"] = "rejected", c.reason
            elif not c.ok:
                row["status"], row["reason"] = "rejected", c.reason
            elif c.digits != digits or len(c.digits) != p.n_dials:
                errs = row["angle_err_deg"] or []
                row["status"], row["reason"] = "rejected", "verifier_disagreement"
                row["cause"] = classify_disagreement(p.n_dials, len(c.e), errs)

        dest = "images" if row["status"] == "accepted" else "rejected"
        (out / dest / f"{cid}.png").write_bytes(png)
        row["image_path"] = f"{dest}/{cid}.png"
        audit.append(row)

        if row["status"] == "rejected":
            ledger.append({"candidate_id": cid, "slice": p.slice, "reason": row["reason"],
                           "cause": row["cause"], "stage": 1 if row["stage1_reason"] else 2,
                           "image_path": row["image_path"],
                           "detail": {"verifier_digits": (row["verifier"] or {}).get("carry", {}).get("digits"),
                                      "truth_digits": digits}})
            continue

        rng = np.random.default_rng(np.random.SeedSequence([seed, i, 2]))
        q2_left = (p.n_dials - p.boundary_dial) if p.slice == "carry_boundary" else int(rng.integers(1, p.n_dials + 1))
        digits_lr = digits[::-1]
        q_rows += build_questions(cid, row["image_path"], q2_left)
        key_rows.append({
            "image_id": cid, "image_path": row["image_path"], "image_sha256": sha, "seed": seed,
            "candidate_index": i, "slice": p.slice, "units": p.units, "n_dials": p.n_dials,
            "V": p.V, "R": p.R, "d": digits, "deltas": deltas, "e_true": [round(x, 6) for x in e_true],
            "boundary_dial": p.boundary_dial, "boundary_side": p.boundary_side,
            "naive_digits": naive_digits(e_true), "mirror_digits": mirror_digits(p.vq, e_true),
            "answers": {"Q1": p.R, "Q2": digits_lr[q2_left - 1]}, "q2_dial_from_left": q2_left,
        })

    write_jsonl(out / "questions.jsonl", q_rows)
    write_jsonl(out / "answer_key.jsonl", key_rows)
    write_jsonl(out / "rejection_ledger.jsonl", ledger)
    write_jsonl(out / "audit_candidates.jsonl", audit)

    by_slice = {s: {"candidates": sum(r["slice"] == s for r in audit),
                    "accepted": sum(r["slice"] == s and r["status"] == "accepted" for r in audit)}
                for s in ("normal", "carry_boundary")}
    summary = {
        "seed": seed, "split": split_of(seed), "n_candidates": n, "boundary_share": boundary_share,
        "n_accepted": len(key_rows), "n_rejected": len(ledger),
        "rejection_rate": len(ledger) / n if n else None,
        "reject_reasons": dict(Counter(r["reason"] for r in ledger)),
        "by_slice": by_slice, "opencv": cv2.__version__, "numpy": np.__version__,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def verify_dataset(ds: Path) -> dict:
    """Re-read every accepted image from disk (pixels only) and compare with the answer key."""
    ds = Path(ds)
    keys = read_jsonl(ds / "answer_key.jsonl")
    rows, sha_bad = [], 0
    for k in keys:
        data = (ds / k["image_path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != k["image_sha256"]:
            sha_bad += 1
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        rd = read_meter_all(img)
        c = rd["carry"]
        rows.append({
            "image_id": k["image_id"], "slice": k["slice"],
            "truth_R": k["R"], "truth_digits": k["d"],
            "agree": {m: bool(r.digits == k["d"]) for m, r in rd.items()},
            "digit_agree": {m: [bool(a == b) for a, b in zip(r.digits, k["d"])] for m, r in rd.items()},
            "status_ok": c.ok,
        })
    write_jsonl(ds / "verification.jsonl", rows)
    n = len(rows)
    agree = sum(r["agree"]["carry"] for r in rows)
    summary = {"n": n, "carry_agree": agree, "carry_agreement": agree / n if n else None,
               "sha256_mismatches": sha_bad}
    (ds / "verification_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
