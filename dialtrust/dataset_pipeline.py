"""Phase 2 pipeline: gated base images -> single-factor twins -> verify -> dedupe -> files.

Base images pass the same gate as Phases 0 and 1 (verifier must agree with the truth).
Twins follow requirement R6.5: a twin the verifier cannot read is kept and flagged; a twin the
verifier reads confidently and gets wrong is rejected; nothing is dropped without a ledger row.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from .meter_pipeline import split_of, write_jsonl
from .perturb import dedupe as D
from .perturb.boundary import gauge_boundary_twin, meter_boundary_twin
from .perturb.ops import FACTORS, LEVELS, PIXEL_OPS, Indeterminate
from .questions import gauge_questions, meter_questions
from .renderer.gauge import gauge_layout, render_gauge
from .renderer.meter import (check_determinacy, encode_png, meter_layout, mirror_digits, naive_digits,
                             observed_positions, render_meter, sample_meter_params, true_digits)
from .renderer.params import sample_gauge_params
from .verifier.gauge_reader import read_gauge
from .verifier.meter_reader import read_meter_all
from .verifier.scale import agrees


def _id(seed: int, fam: str, idx: int, factor: str, level: int) -> str:
    return hashlib.sha256(f"dialtrust-p2|{seed}|{fam}|{idx}|{factor}|{level}".encode()).hexdigest()[:16]


def _decode(data: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def verify_gauge_image(img, p) -> dict:
    spec = p.scale_spec()
    rd = read_gauge(img, spec)
    if not rd.ok:
        return {"status": "unreadable", "reason": rd.reason, "reading": rd.value}
    ok, err = agrees(p.value, rd.value, spec)
    return {"status": "agree" if ok else "disagree", "reason": "" if ok else "reading_disagrees",
            "reading": rd.value, "fraction_error": err}


def verify_meter_image(img, p) -> dict:
    digits = true_digits(p.vq, p.n_dials)
    rd = read_meter_all(img)
    c = rd["carry"]
    if not c.e:
        return {"status": "unreadable", "reason": c.reason, "reading": None}
    if len(c.e) != p.n_dials:
        return {"status": "unreadable", "reason": "dial_count_mismatch", "reading": None}
    if not c.ok:
        return {"status": "unreadable", "reason": c.reason, "reading": c.value}
    return {"status": "agree" if c.digits == digits else "disagree",
            "reason": "" if c.digits == digits else "reading_disagrees", "reading": c.value,
            "naive_agrees": rd["naive"].digits == digits}


def _ledger(image_id, base_id, factor, level, reason, stage, detail=None, image_path=None):
    return {"image_id": image_id, "base_id": base_id, "factor": factor, "level": level, "reason": reason,
            "stage": stage, "detail": detail or {}, "image_path": image_path}


def _make_bases(seed, n_g, n_m, ledger):
    bases, kept = [], []

    def add(fam, idx, p, img, png):
        h = D.dhash(img)
        for k in kept:
            if k["family"] == fam and D.hamming(k["dhash"], h) <= D.HAMMING_MAX:
                ledger.append(_ledger(_id(seed, fam, idx, "none", 0), None, "none", 0, "near_duplicate", "dedupe",
                                      {"duplicate_of": k["image_id"], "hamming": D.hamming(k["dhash"], h)}))
                return False
        bid = _id(seed, fam, idx, "none", 0)
        kept.append({"family": fam, "dhash": h, "image_id": bid})
        bases.append({"family": fam, "idx": idx, "id": bid, "params": p, "img": img, "png": png})
        return True

    i = got = 0
    while got < n_g and i < 20 * n_g + 20:
        p = sample_gauge_params(seed, i)
        png = encode_png(render_gauge(p))
        img = _decode(png)
        v = verify_gauge_image(img, p)
        bid = _id(seed, "A", i, "none", 0)
        if v["status"] != "agree":
            ledger.append(_ledger(bid, None, "none", 0, v["reason"] or "unreadable_base", "base_gate", v))
        elif add("A", i, p, img, png):
            got += 1
        i += 1
    i = got = 0
    while got < n_m and i < 20 * n_m + 20:
        p = sample_meter_params(seed, i, 0.0)
        if p.n_dials != (4, 5)[got % 2]:               # stratify: alternate 4- and 5-dial bases
            i += 1
            continue
        bid = _id(seed, "B", i, "none", 0)
        r = check_determinacy(p.vq, list(p.deltas), p.slice)
        if r:
            ledger.append(_ledger(bid, None, "none", 0, r, "base_gate"))
            i += 1
            continue
        png = encode_png(render_meter(p))
        img = _decode(png)
        v = verify_meter_image(img, p)
        if v["status"] != "agree":
            ledger.append(_ledger(bid, None, "none", 0, v["reason"] or "unreadable_base", "base_gate", v))
        elif add("B", i, p, img, png):
            got += 1
        i += 1
    return bases


def _twin(seed, base, fi, factor, level, rng):
    """Return (params, OpResult-like dict). Raises Indeterminate."""
    fam, p = base["family"], base["params"]
    if factor == "needle_near_boundary":
        if fam == "A":
            q, info = gauge_boundary_twin(p, level, rng)
            img = render_gauge(q)
        else:
            q, info = meter_boundary_twin(p, level)
            img = render_meter(q)
        return q, {"image": img, "params": info, "bytes": None, "ext": ".png"}
    layout = gauge_layout(p) if fam == "A" else meter_layout(p)
    res = PIXEL_OPS[factor](base["img"], level, rng, layout)
    return p, {"image": res.image, "params": res.params, "bytes": res.file_bytes, "ext": res.ext}


def apply_dedupe(recs: list[dict], ledger: list[dict]) -> dict:
    """Four passes (exact, no visible change, indistinct levels, cross-base near duplicate).


    recs need: image_id, base_id, family, factor, level, bytes, img, base_img. Adds sha, dhash, mad,
    frac_changed to each rec. Every drop appends a ledger row. Returns the surviving recs by image_id.
    """
    alive = {r["image_id"]: r for r in recs}
    seen: dict[str, str] = {}
    for r in recs:                                             # 1. exact
        r["sha"] = hashlib.sha256(r["bytes"]).hexdigest()
        if r["sha"] in seen:
            ledger.append(_ledger(r["image_id"], r["base_id"], r["factor"], r["level"], "duplicate_exact",
                                  "dedupe", {"duplicate_of": seen[r["sha"]]}))
            alive.pop(r["image_id"])
        else:
            seen[r["sha"]] = r["image_id"]
    for r in recs:                                             # 2. twin must visibly differ from its base
        if r["factor"] == "none" or r["image_id"] not in alive:
            continue
        r["mad"], r["frac_changed"] = D.change_stats(r["base_img"], r["img"])
        if not D.meaningful_change(r["base_img"], r["img"]):
            ledger.append(_ledger(r["image_id"], r["base_id"], r["factor"], r["level"], "no_visible_change",
                                  "dedupe", {"mad": r["mad"], "frac_changed": r["frac_changed"]}))
            alive.pop(r["image_id"])
    groups = defaultdict(list)
    for r in recs:
        if r["factor"] != "none" and r["image_id"] in alive:
            groups[(r["base_id"], r["factor"])].append(r)
    for rs in groups.values():                                 # 3. adjacent levels must be distinguishable
        prev = None
        for r in sorted(rs, key=lambda x: x["level"]):
            if prev is not None and not D.distinguishable_levels(prev["img"], r["img"]):
                ledger.append(_ledger(r["image_id"], r["base_id"], r["factor"], r["level"], "indistinct_level",
                                      "dedupe", {"same_as_level": prev["level"]}))
                alive.pop(r["image_id"])
            else:
                prev = r
    for r in recs:
        r["dhash"] = D.dhash(r["img"])
    items = [{"image_id": r["image_id"], "base_id": r["base_id"], "family": r["family"], "dhash": r["dhash"]}
             for r in recs if r["image_id"] in alive]
    for kept_id, dropped_id, dist in D.find_cross_base_duplicates(items):      # 4. cross-base near duplicates
        r = alive.pop(dropped_id)
        ledger.append(_ledger(dropped_id, r["base_id"], r["factor"], r["level"], "near_duplicate", "dedupe",
                              {"duplicate_of": kept_id, "hamming": dist}))
    return alive


def generate_dataset(n_gauges: int, n_meters: int, seed: int, out: Path) -> dict:
    out = Path(out)
    for sub in ("images", "rejected"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    ledger: list[dict] = []
    bases = _make_bases(seed, n_gauges, n_meters, ledger)
    recs: list[dict] = []
    for b in bases:                                            # base images first, so they win dedupe ties
        fam = b["family"]
        q2 = None
        if fam == "B":
            q2 = int(np.random.default_rng(np.random.SeedSequence([seed, b["idx"], 3])).integers(1, b["params"].n_dials + 1))
        b["q2"] = q2
        recs.append({"image_id": b["id"], "base_id": b["id"], "family": fam, "factor": "none", "level": 0,
                     "params": b["params"], "img": b["img"], "bytes": b["png"], "ext": ".png",
                     "perturbation": {}, "verifier": {"status": "agree", "reason": ""}, "q2": q2,
                     "base_img": b["img"]})
    for b in bases:
        fam = b["family"]
        for fi, factor in enumerate(FACTORS):
            rng_seed = [seed, 0 if fam == "A" else 1, b["idx"], fi]
            for level in LEVELS:
                tid = _id(seed, fam, b["idx"], factor, level)
                rng = np.random.default_rng(np.random.SeedSequence(rng_seed))     # same stream for every level
                try:
                    tp, res = _twin(seed, b, fi, factor, level, rng)
                except Indeterminate as e:
                    ledger.append(_ledger(tid, b["id"], factor, level, str(e) or "indeterminate", "perturbation"))
                    continue
                data = res["bytes"] or encode_png(res["image"])
                img = _decode(data)
                v = verify_gauge_image(img, tp) if fam == "A" else verify_meter_image(img, tp)
                if v["status"] == "disagree":
                    rp = f"rejected/{tid}{res['ext']}"
                    (out / rp).write_bytes(data)
                    ledger.append(_ledger(tid, b["id"], factor, level, "verifier_disagreement", "verifier_gate",
                                          {"verifier": v, "perturbation": res["params"]}, rp))
                    continue
                q2 = b["q2"]
                if fam == "B" and factor == "needle_near_boundary":
                    q2 = tp.n_dials - tp.boundary_dial
                recs.append({"image_id": tid, "base_id": b["id"], "family": fam, "factor": factor, "level": level,
                             "params": tp, "img": img, "bytes": data, "ext": res["ext"],
                             "perturbation": res["params"], "verifier": v, "q2": q2, "base_img": b["img"]})

    alive = apply_dedupe(recs, ledger)
    final = [r for r in recs if r["image_id"] in alive]
    final_ids = {r["image_id"] for r in final}
    # a base dropped late would orphan its twins; bases are first in order and mutually distinct, so this
    # cannot happen, and the assert keeps it that way.
    assert all(r["base_id"] in final_ids for r in final)

    manifest, keys, questions = [], [], []
    for r in final:
        fam, p, iid = r["family"], r["params"], r["image_id"]
        path = f"images/{iid}{r['ext']}"
        (out / path).write_bytes(r["bytes"])
        h, w = r["img"].shape[:2]
        flags = ["verifier_unreadable"] if r["verifier"]["status"] == "unreadable" else []
        manifest.append({
            "image_id": iid, "base_id": r["base_id"], "family": fam, "factor": r["factor"], "level": r["level"],
            "scale_type": p.scale_type if fam == "A" else "meter", "units": p.units,
            "dial_count": None if fam == "A" else p.n_dials, "slice": "normal",
            "image_path": path, "sha256": r["sha"], "dhash": D.hash_hex(r["dhash"]), "width": w, "height": h,
            "mad_vs_base": round(r.get("mad", 0.0), 4), "frac_changed_vs_base": round(r.get("frac_changed", 0.0), 6),
            "perturbation": r["perturbation"], "verifier_status": r["verifier"]["status"],
            "verifier_reason": r["verifier"]["reason"], "flags": flags, "seed": seed,
        })
        if fam == "A":
            keys.append({"image_id": iid, "base_id": r["base_id"], "family": "A", "scale_type": p.scale_type,
                         "units": p.units, "truth_value": p.value, "params": p.to_dict(),
                         "answers": {"Q1": p.value}})
            questions += gauge_questions.build_questions(iid, path)
        else:
            e = observed_positions(p.vq, list(p.deltas))
            d = true_digits(p.vq, p.n_dials)
            keys.append({"image_id": iid, "base_id": r["base_id"], "family": "B", "units": p.units,
                         "n_dials": p.n_dials, "V": p.V, "R": p.R, "d": d, "deltas": list(p.deltas),
                         "e_true": [round(x, 6) for x in e], "naive_digits": naive_digits(e),
                         "mirror_digits": mirror_digits(p.vq, e), "q2_dial_from_left": r["q2"],
                         "answers": {"Q1": p.R, "Q2": d[::-1][r["q2"] - 1]}})
            questions += meter_questions.build_questions(iid, path, r["q2"])
    write_jsonl(out / "manifest.jsonl", manifest)
    write_jsonl(out / "answer_key.jsonl", keys)
    write_jsonl(out / "questions.jsonl", questions)
    write_jsonl(out / "rejection_ledger.jsonl", ledger)

    cell = lambda rows: Counter((x["factor"], x["level"]) for x in rows)  # noqa: E731
    twins = [m for m in manifest if m["factor"] != "none"]
    summary = {
        "seed": seed, "split": split_of(seed), "n_gauge_bases": sum(b["family"] == "A" for b in bases),
        "n_meter_bases": sum(b["family"] == "B" for b in bases), "n_images": len(manifest), "n_twins": len(twins),
        "n_rejected": len(ledger), "reject_reasons": dict(Counter(r["reason"] for r in ledger)),
        "reject_stages": dict(Counter(r["stage"] for r in ledger)),
        "twins_by_cell": {f"{f}|{l}": c for (f, l), c in sorted(cell(twins).items())},
        "verifier_status": dict(Counter(m["verifier_status"] for m in twins)),
        "coverage": {"scale_types": sorted({m["scale_type"] for m in manifest if m["family"] == "A"}),
                     "units": sorted({m["units"] for m in manifest}),
                     "dial_counts": sorted({m["dial_count"] for m in manifest if m["dial_count"]})},
        "opencv": cv2.__version__, "numpy": np.__version__,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary
