"""Phase 2 report: perturbation design, manifest statistics, verifier outcomes, dedupe. Computed from files."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from ..meter_pipeline import read_jsonl, split_of
from ..perturb import dedupe as D
from ..perturb import ops
from ..scoring.stats import fmt_rate

FAM = {"A": "gauges (Family A)", "B": "meters (Family B)"}


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def _montage(ds: Path, manifest, fam: str, out_path: Path) -> bool:
    bases = [m for m in manifest if m["family"] == fam and m["factor"] == "none"]
    if not bases:
        return False
    base = bases[0]
    tw = {(m["factor"], m["level"]): m for m in manifest if m["base_id"] == base["image_id"]}
    width = 330 if fam == "B" else 200
    cells = []
    for f in ("none", *ops.FACTORS):
        for lv in ((0,) if f == "none" else ops.LEVELS):
            m = base if f == "none" else tw.get((f, lv))
            if m is None:
                img = np.full((int(width * (0.3 if fam == "B" else 1.0)), width, 3), 120, np.uint8)
                label = f"{f} L{lv} (not kept)"
            else:
                img = cv2.imread(str(ds / m["image_path"]))
                img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])))
                label = f"{f} L{lv}" if f != "none" else "base"
            cv2.putText(img, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1, cv2.LINE_AA)
            cells.append(img)
    h = max(c.shape[0] for c in cells)
    cells = [cv2.copyMakeBorder(c, 0, h - c.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40)) for c in cells]
    while len(cells) % 3:
        cells.append(np.zeros_like(cells[0]))
    grid = np.vstack([np.hstack(cells[i:i + 3]) for i in range(0, len(cells), 3)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return True


def write_phase2_report(ds: Path, out: Path, allow_non_heldout: bool = False) -> None:
    ds, out = Path(ds), Path(out)
    summary = json.loads((ds / "summary.json").read_text(encoding="utf-8"))
    split = split_of(summary["seed"])
    if split != "heldout" and not allow_non_heldout:
        raise SystemExit(f"refusing to report numbers from seed {summary['seed']} (split={split}); "
                         "use --allow-non-heldout for a labelled non-held-out report")
    man = read_jsonl(ds / "manifest.jsonl")
    keys = {k["image_id"]: k for k in read_jsonl(ds / "answer_key.jsonl")}
    ledger = read_jsonl(ds / "rejection_ledger.jsonl")
    bases = [m for m in man if m["factor"] == "none"]
    twins = [m for m in man if m["factor"] != "none"]
    n_base = Counter(m["family"] for m in bases)
    L: list[str] = []
    A = L.append
    label = "HELD-OUT" if split == "heldout" else f"NOT HELD-OUT ({split})"
    A("# DialTrust Phase 2 report: paired perturbation dataset\n")
    A(f"Dataset seed **{summary['seed']}** (split: **{label}**). OpenCV {summary['opencv']}, NumPy {summary['numpy']}. "
      "Every number is computed from `manifest.jsonl`, `answer_key.jsonl` and `rejection_ledger.jsonl`.\n")

    # ---- 1 summary
    A("## 1. Dataset summary\n")
    A(_table(["", "gauges (A)", "meters (B)", "total"],
             [["base images", n_base["A"], n_base["B"], len(bases)],
              ["twins kept", sum(m["family"] == "A" for m in twins), sum(m["family"] == "B" for m in twins), len(twins)],
              ["images in manifest", sum(m["family"] == "A" for m in man), sum(m["family"] == "B" for m in man), len(man)]]) + "\n")
    A(f"Rows in the rejection ledger: {len(ledger)}.\n")
    cov = summary["coverage"]
    A(f"Coverage of the base images: gauge scale types {cov['scale_types']}; units {cov['units']}; "
      f"meter dial counts {cov['dial_counts']}.\n")

    # ---- 2 design
    A("## 2. Perturbation design (fixed before any held-out run)\n")
    A("Each twin changes one factor of its base image. Seven factors are pixel operations applied to the finished "
      "base image. The eighth, `needle_near_boundary`, changes parameters and re-renders. The same random stream "
      "is used for the three levels of a factor, so placement and orientation are shared and only the magnitude "
      "changes.\n")
    A(_table(["factor", "level 1", "level 2", "level 3"], [
        ["glare", *[f"peak opacity {a}, radius {r} x dial R" for a, r in zip(ops.GLARE_ALPHA, ops.GLARE_RADIUS)]],
        ["motion_blur", *[f"length {x} x dial R" for x in ops.BLUR_LEN]],
        ["perspective_tilt", *[f"{x} deg plane tilt" for x in ops.TILT_DEG]],
        ["low_light", *[f"gain {g}, noise sigma {s}" for g, s in zip(ops.LOW_GAIN, ops.LOW_NOISE)]],
        ["needle_occlusion", *[f"hides {a}-{b} of needle length (tip stays visible)" for a, b in ops.OCCLUDE_SPAN]],
        ["jpeg_compression", *[f"quality {q}" for q in ops.JPEG_Q]],
        ["background_clutter", *[f"{n} distractors outside the dials" for n in ops.CLUTTER_ITEMS]],
        ["needle_near_boundary", "meter: pointer 0.20 digit from a boundary; gauge: 3rd tick from a scale end",
         "meter: 0.08 from a boundary; gauge: 2nd tick from a scale end",
         "meter: crossed 0.08 past a boundary; gauge: nearest tick to a scale end"]]) + "\n")
    A("Notes: glare is re-placed (up to 40 tries) until the needle tip stays below 50% glare opacity, otherwise the "
      "twin is rejected as `perturbation` stage. Occlusion and clutter never touch the dial discs, the units text, "
      "or the needle tip. For meters the boundary factor changes one dial's pointer offset, so the true reading is "
      "unchanged. For gauges it moves the value toward a scale end, so the gauge truth changes and the pairing with "
      "the base is by style and layout only.\n")

    # ---- 3 pairing invariants
    A("## 3. Pairing check\n")
    same = diff = 0
    bad = []
    for m in twins:
        k, kb = keys[m["image_id"]], keys[m["base_id"]]
        truth = (lambda x: x["truth_value"] if x["family"] == "A" else x["R"])
        if truth(k) == truth(kb):
            same += 1
        else:
            diff += 1
            if not (m["family"] == "A" and m["factor"] == "needle_near_boundary"):
                bad.append(m["image_id"])
    A(f"Twins whose true answer equals their base's answer: {same}/{len(twins)}. Twins with a different answer: "
      f"{diff} (expected only for gauge `needle_near_boundary`). Unexpected answer changes: "
      f"**{len(bad)}**{' ' + str(bad) if bad else ''}.\n")

    # ---- 4 cell counts
    A("## 4. Twins kept per factor and level\n")
    fam_rows = []
    attempts = {f: n_base[f] for f in ("A", "B")}
    for f in ops.FACTORS:
        row = [f]
        for lv in ops.LEVELS:
            kept = sum(1 for m in twins if m["factor"] == f and m["level"] == lv)
            row.append(f"{kept}/{sum(attempts.values())}")
        fam_rows.append(row)
    A("Kept twins out of attempted (one attempt per base image).\n")
    A(_table(["factor", "level 1", "level 2", "level 3"], fam_rows) + "\n")
    A(f"Sample sizes are small by construction in the committed sample ({len(bases)} bases). "
      "Any rate below is flagged `low n` when its denominator is under 10.\n")

    # ---- 5 verifier outcomes
    A("## 5. Classical verifier outcome on the twins\n")
    A("`agree`: the independent reader read the twin and matched the truth. `unreadable`: the reader refused "
      "(twin kept, flagged `verifier_unreadable`, answer determinate by construction). `disagree`: the reader read "
      "confidently and was wrong (twin rejected to the ledger). This is a measurement of the classical reader under "
      "each factor, not of any multimodal model.\n")
    rej_dis = Counter((r["factor"], r["level"]) for r in ledger if r["reason"] == "verifier_disagreement")
    vrows = []
    for f in ops.FACTORS:
        for lv in ops.LEVELS:
            cell = [m for m in twins if m["factor"] == f and m["level"] == lv]
            ag = sum(m["verifier_status"] == "agree" for m in cell)
            un = sum(m["verifier_status"] == "unreadable" for m in cell)
            dis = rej_dis[(f, lv)]
            n = len(cell) + dis
            vrows.append([f, lv, n, ag, un, dis, fmt_rate(ag, n)])
    A(_table(["factor", "level", "n read", "agree", "unreadable", "disagree (rejected)", "agree rate"], vrows) + "\n")
    why = Counter(m["verifier_reason"] for m in twins if m["verifier_status"] == "unreadable")
    A(f"Reasons the verifier refused kept twins: {dict(why) if why else 'none'}.\n")
    tot_dis = sum(rej_dis.values())
    A(f"**Selection effect.** {tot_dis} twin(s) were removed because the classical reader confidently misread them. "
      "Those are cases where a classical reader fails, which is not the same as cases where a multimodal model "
      "fails, but the removal still thins those cells. The counts above show where it happens.\n")

    # ---- 6 ledger
    A("## 6. Rejection ledger\n")
    lrows = Counter((r["reason"], r["stage"], r["factor"]) for r in ledger)
    if lrows:
        A(_table(["reason", "stage", "factor", "count"],
                 [[a, b, c, n] for (a, b, c), n in sorted(lrows.items())]) + "\n")
    else:
        A("No rows.\n")

    # ---- 7 dedupe
    A("## 7. Deduplication and meaningful variation\n")
    A(f"Rules: exact SHA-256; cross-base dHash ({D.HASH_SIZE * D.HASH_SIZE}-bit) Hamming distance <= "
      f"{D.HAMMING_MAX} within a family; a twin must change the pixels (mean gray difference >= {D.MIN_MAD} or "
      f">= {D.MIN_FRAC} of pixels moved by more than {D.PIXEL_DELTA} levels); adjacent levels of one factor must "
      f"differ (>= {D.LEVEL_MAD} or >= {D.LEVEL_FRAC}).\n")
    drows = Counter(r["reason"] for r in ledger if r["stage"] == "dedupe")
    A(f"Rows dropped by dedupe: {dict(drows) if drows else 'none'}.\n")
    hs = {m["image_id"]: int(m["dhash"], 16) for m in man}
    for fam in ("A", "B"):
        ms = [m for m in man if m["family"] == fam]
        dists = [D.hamming(hs[a["image_id"]], hs[b["image_id"]]) for i, a in enumerate(ms) for b in ms[i + 1:]
                 if a["base_id"] != b["base_id"]]
        if dists:
            A(f"- {FAM[fam]}: smallest cross-base Hamming distance among kept images = {min(dists)} bits "
              f"(threshold {D.HAMMING_MAX}); median {int(np.median(dists))}.")
    A("")
    mrows = []
    mono = []
    for f in ops.PIXEL_FACTORS:
        vals = []
        for lv in ops.LEVELS:
            c = [m for m in twins if m["factor"] == f and m["level"] == lv]
            vals.append((np.mean([m["mad_vs_base"] for m in c]) if c else float("nan"),
                         np.mean([m["frac_changed_vs_base"] for m in c]) if c else float("nan")))
        mrows.append([f, *[f"{v[0]:.2f} / {100 * v[1]:.2f}%" for v in vals]])
        mono.append((f, all(vals[i][0] < vals[i + 1][0] for i in range(2)) or
                     all(vals[i][1] < vals[i + 1][1] for i in range(2))))
    bvals = []
    for lv in ops.LEVELS:
        c = [m for m in twins if m["factor"] == "needle_near_boundary" and m["level"] == lv]
        bvals.append((np.mean([m["mad_vs_base"] for m in c]) if c else float("nan"),
                      np.mean([m["frac_changed_vs_base"] for m in c]) if c else float("nan")))
    mrows.append(["needle_near_boundary (not a pixel-severity factor)",
                  *[f"{v[0]:.2f} / {100 * v[1]:.2f}%" for v in bvals]])
    A("Mean gray difference to the base / share of pixels changed by more than "
      f"{D.PIXEL_DELTA} levels:\n")
    A(_table(["factor", "level 1", "level 2", "level 3"], mrows) + "\n")
    non = [f for f, ok in mono if not ok]
    A(f"Pixel factors whose severity increases monotonically (by either measure): {[f for f, ok in mono if ok]}. "
      f"Not monotone: {non if non else 'none'}. `needle_near_boundary` severity is the pointer-to-boundary "
      "distance (meters) or tick rank from the scale end (gauges), checked in the test suite, not by pixel "
      "difference.\n")

    # ---- findings
    A("## 8. Findings (generated from the tables above)\n")
    rate = {}
    for f in ops.FACTORS:
        for lv in ops.LEVELS:
            cell = [m for m in twins if m["factor"] == f and m["level"] == lv]
            n = len(cell) + rej_dis[(f, lv)]
            rate[(f, lv)] = (sum(m["verifier_status"] == "agree" for m in cell), n)
    full = [f for f in ops.FACTORS if all(rate[(f, lv)][1] and rate[(f, lv)][0] == rate[(f, lv)][1] for lv in ops.LEVELS)]
    A(f"- The classical reader matched the truth on every twin of: {full if full else 'none'}.")
    worst = sorted(ops.PIXEL_FACTORS, key=lambda f: rate[(f, 3)][0] / max(1, rate[(f, 3)][1]))[:3]
    A("- Lowest level-3 agreement among pixel factors: " + "; ".join(
        f"{f} {rate[(f, 3)][0]}/{rate[(f, 3)][1]}" for f in worst) + ".")
    tot_un = sum(1 for m in twins if m["verifier_status"] == "unreadable")
    A(f"- {tot_un} of {len(twins)} kept twins are flagged `verifier_unreadable`; they are kept because the "
      "perturbation preserves the scene, not because anything read them.")
    nel = sum(1 for r in ledger if r["reason"] == "no_eligible_dial")
    nb_m = sum(1 for m in bases if m["family"] == "B")
    A(f"- Meter `needle_near_boundary`: {nel} twin attempt(s) ({nel // 3} of {nb_m} meter bases) were rejected as "
      "`no_eligible_dial`. The factor needs a dial whose true position is within 0.22 digit of a digit boundary; "
      "bases without one cannot carry the factor at the allowed 0.30 offset limit.")
    A("")
    # ---- 9 montage
    A("## 9. Example twins\n")
    assets = out.parent / "phase2_assets"
    for fam, name in (("A", "gauge"), ("B", "meter")):
        if _montage(ds, man, fam, assets / f"montage_{name}.jpg"):
            A(f"### {FAM[fam]}: one base image and its twins\n")
            A(f"![{name} twins](phase2_assets/montage_{name}.jpg)\n")

    # ---- 9 limitations
    A("## 10. Limitations\n")
    A("- Perturbations are simulated on synthetic renders. Real glare, blur and lighting are not identical.")
    A("- Severity levels were fixed by design, and three were revised after looking at a dev sample (motion-blur "
      "lengths, tilt camera distance, glare tip threshold) because the earlier values made the answer visually "
      "indefensible or the geometry unrealistic. No level was changed using verifier results.")
    A("- The classical verifier is unchanged from Phase 1. It was not made robust to perturbations on purpose.")
    A("- Twins the verifier cannot read are kept on the argument that the perturbation preserves the scene. "
      "That argument rests on the visibility checks in section 2, not on an independent reading.")
    A("- Gauge `needle_near_boundary` changes the answer, so it is not a paired comparison on the same truth.")
    A("- The sample is small. Cells hold one observation per base image.")
    A("- Run history for the held-out seed 7101: it was generated twice. The first run drew meter dial counts "
      "at random and produced only 4-dial meters, which breaks the requirement to vary dial count. Only the "
      "coverage block of that run was read. The sampler was changed to alternate 4 and 5 dials and the run was "
      "repeated. No outcome table from the first run was seen.")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
