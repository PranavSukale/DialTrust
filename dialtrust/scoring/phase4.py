"""Phase 4 scorer: enriches Phase 3 results with taxonomy, heatmap data, calibration and billing.

Input:  a results directory written by `evaluate` (results.jsonl + summary.json)
        and the dataset's answer_key.jsonl and manifest.jsonl.
Output: enriched_results.jsonl, heatmap.json, calibration.json, billing.json, phase4_summary.json
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from ..meter_pipeline import read_jsonl
from ..scoring.basic import family_of
from ..scoring.billing import pair_meters_for_billing, sample_tariff, score_q3
from ..scoring.calibration import calibration_bins, ece, high_conf_wrong
from ..scoring.stats import MIN_CELL_N, fmt_rate, wilson_ci
from ..scoring.taxonomy import CLASSES, classify

BILLING_N_PAIRS = 20
BILLING_SEED = 9999


def _load(results_dir: Path, dataset: Path):
    rows = read_jsonl(results_dir / "results.jsonl")
    keys = {k["image_id"]: k for k in read_jsonl(dataset / "answer_key.jsonl")}
    man_path = dataset / "manifest.jsonl"
    man = {m["image_id"]: m for m in read_jsonl(man_path)} if man_path.exists() else {}
    return rows, keys, man


def _write(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")


def _heatmap_cell(rows) -> dict:
    n = len(rows)
    k = sum(r["score"]["correct"] for r in rows)
    lo, hi = wilson_ci(k, n)
    tax = Counter(r.get("taxonomy", "other") for r in rows)
    return {"n": n, "correct": k, "accuracy": k / n if n else None,
            "ci95": [round(lo, 4), round(hi, 4)], "low_n": n < MIN_CELL_N,
            "taxonomy": dict(tax)}


def run_phase4(results_dir: Path, dataset: Path, out_dir: Path | None = None) -> dict:
    results_dir, dataset = Path(results_dir), Path(dataset)
    out_dir = Path(out_dir) if out_dir else results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, keys, man = _load(results_dir, dataset)

    # ---- taxonomy
    for r in rows:
        iid = r["question_id"].rsplit("-", 1)[0]
        k = keys.get(iid, {})
        r["taxonomy"] = classify(r, k)

    _write_jsonl(out_dir / "enriched_results.jsonl", rows)

    # ---- heatmap: accuracy per model × factor × level
    heatmap = {}
    for mid in sorted({r["model_id"] for r in rows}):
        mr = [r for r in rows if r["model_id"] == mid]
        cells = {}
        # overall
        cells["overall"] = _heatmap_cell(mr)
        # per family × qtype
        for fam in ("A", "B"):
            for qt in ("Q1", "Q2"):
                sub = [r for r in mr if r["family"] == fam and r["type"] == qt]
                if sub:
                    cells[f"{fam}-{qt}"] = _heatmap_cell(sub)
        # per factor × level
        for r in mr:
            fl = f"{r['factor']}|{r['level']}"
            cells.setdefault(fl, [])
            if isinstance(cells[fl], list):
                cells[fl].append(r)
        for k2 in list(cells.keys()):
            if isinstance(cells[k2], list):
                cells[k2] = _heatmap_cell(cells[k2])
        # per scale_type (gauge only)
        for st in ("linear", "log", "dual"):
            sub = [r for r in mr if r["family"] == "A"
                   and man.get(r["question_id"].rsplit("-", 1)[0], {}).get("scale_type") == st]
            if sub:
                cells[f"scale_{st}"] = _heatmap_cell(sub)
        # taxonomy breakdown overall
        tax_all = Counter(r["taxonomy"] for r in mr)
        cells["taxonomy_overall"] = {c: tax_all.get(c, 0) for c in CLASSES}
        heatmap[mid] = cells
    _write(out_dir / "heatmap.json", heatmap)

    # ---- calibration
    calib = {}
    for mid in sorted({r["model_id"] for r in rows}):
        mr = [r for r in rows if r["model_id"] == mid]
        bins = calibration_bins(mr)
        calib[mid] = {"bins": bins, "ece": round(ece(bins), 4), "high_conf_wrong": high_conf_wrong(mr)}
    _write(out_dir / "calibration.json", calib)

    # ---- billing
    all_keys = list(keys.values())
    pairs = pair_meters_for_billing(all_keys, BILLING_SEED, BILLING_N_PAIRS)
    billing_rows = []
    model_q1 = defaultdict(dict)   # model_id -> image_id -> reading
    for r in rows:
        if r["type"] == "Q1" and r["parsed"]["valid"] and r["parsed"]["reading"] is not None:
            iid = r["question_id"].rsplit("-", 1)[0]
            model_q1[r["model_id"]][iid] = float(r["parsed"]["reading"])
    billing_summary = {}
    for mid in sorted(model_q1.keys()):
        q1 = model_q1[mid]
        pair_scores = []
        for p in pairs:
            prev_r = q1.get(p["prev_key"]["image_id"])
            curr_r = q1.get(p["curr_key"]["image_id"])
            sc = score_q3(p["prev_key"]["R"], p["curr_key"]["R"], prev_r, curr_r, p["tariff"])
            pair_scores.append({
                "prev_id": p["prev_key"]["image_id"], "curr_id": p["curr_key"]["image_id"],
                "units": p["tariff"].units, "true_consumption": p["true_consumption"],
                "true_bill": p["true_bill"], **sc})
        billed = [s for s in pair_scores if s["bill_model"] is not None]
        errs_r = [s["error_rupees"] for s in billed]
        errs_p = [s["error_pct"] for s in billed if s["error_pct"] is not None and s["error_pct"] != float("inf")]
        billing_summary[mid] = {
            "n_pairs": len(pairs), "n_scored": len(billed),
            "mean_error_rupees": round(sum(errs_r) / len(errs_r), 2) if errs_r else None,
            "max_error_rupees": round(max(errs_r), 2) if errs_r else None,
            "mean_error_pct": round(sum(errs_p) / len(errs_p), 2) if errs_p else None,
            "pairs": pair_scores}
        billing_rows += [{"model_id": mid, **s} for s in pair_scores]
    _write(out_dir / "billing.json", billing_summary)
    _write_jsonl(out_dir / "billing_rows.jsonl", billing_rows)

    # ---- phase4 summary
    summary = {
        "results_dir": str(results_dir), "dataset": str(dataset),
        "n_rows": len(rows), "models": list(heatmap.keys()),
        "taxonomy_counts": {mid: heatmap[mid]["taxonomy_overall"] for mid in heatmap},
        "calibration_ece": {mid: calib[mid]["ece"] for mid in calib},
        "billing_mean_error_rupees": {mid: billing_summary[mid]["mean_error_rupees"]
                                       for mid in billing_summary},
    }
    _write(out_dir / "phase4_summary.json", summary)
    return summary
