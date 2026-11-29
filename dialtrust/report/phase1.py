"""Phase 1 validation report. Every number is computed from the dataset files."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from ..meter_pipeline import read_jsonl, split_of
from ..scoring.stats import fmt_rate

SLICES = ("normal", "carry_boundary")
READERS = (("carry", "carry-aware (resolved)"), ("carry_raw", "carry rule, raw lower pointer"),
           ("naive", "naive floor(e_k)"))
CARRY_SENSITIVE_GAP = 0.50      # boundary slice must separate naive from carry by at least 50 points


def _table(header: list, rows: list) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def write_phase1_report(ds: Path, out: Path, allow_non_heldout: bool = False) -> None:
    ds, out = Path(ds), Path(out)
    summary = json.loads((ds / "summary.json").read_text(encoding="utf-8"))
    seed = summary["seed"]
    split = split_of(seed)
    if split != "heldout" and not allow_non_heldout:
        raise SystemExit(f"refusing to report numbers from seed {seed} (split={split}). "
                         "Reported numbers must come from the held-out range; use --allow-non-heldout "
                         "for a labelled non-held-out report.")
    audit = read_jsonl(ds / "audit_candidates.jsonl")
    keys = {k["image_id"]: k for k in read_jsonl(ds / "answer_key.jsonl")}
    ledger = read_jsonl(ds / "rejection_ledger.jsonl")
    ver_path = ds / "verification_summary.json"
    ver = json.loads(ver_path.read_text(encoding="utf-8")) if ver_path.exists() else None

    L: list[str] = []
    A = L.append
    A("# DialTrust Phase 1 report: multi-dial meter (Family B)\n")
    label = "HELD-OUT" if split == "heldout" else f"NOT HELD-OUT ({split})"
    A(f"Dataset seed **{seed}** (split: **{label}**). Candidates: {summary['n_candidates']}, "
      f"boundary share requested: {summary['boundary_share']}. OpenCV {summary['opencv']}, "
      f"NumPy {summary['numpy']}.\n")
    A("Contract: `docs/meter_spec.md`. Every number below is computed from `audit_candidates.jsonl`, "
      "`answer_key.jsonl` and `rejection_ledger.jsonl` in the dataset folder.\n")

    # ---- 1. candidates and rejections
    A("## 1. Candidates, acceptance and rejection\n")
    reasons = sorted({r["reason"] for r in ledger})
    cand_rows = []
    for s in SLICES:
        cand = [r for r in audit if r["slice"] == s]
        acc = [r for r in cand if r["status"] == "accepted"]
        cand_rows.append([s, len(cand), len(acc), len(cand) - len(acc),
                          f"{100 * (len(cand) - len(acc)) / len(cand):.1f}%" if cand else "n/a"])
    cand_rows.append(["all", len(audit), summary["n_accepted"], summary["n_rejected"],
                      f"{100 * summary['n_rejected'] / max(1, len(audit)):.1f}%"])
    A(_table(["slice", "candidates", "accepted", "rejected", "rejection rate"], cand_rows) + "\n")
    rrows = []
    for rs in reasons:
        for stage in (1, 2):
            cnt = [sum(1 for r in ledger if r["reason"] == rs and r["stage"] == stage and r["slice"] == s) for s in SLICES]
            if sum(cnt):
                rrows.append([rs, f"stage {stage}", *cnt])
    A("Rejections by reason (stage 1 = determinacy rules on true parameters, stage 2 = verifier on pixels):\n")
    A(_table(["reason", "stage", *SLICES], rrows) if rrows else "No rejections.")
    A("")
    for must in ("margin_too_small", "verifier_disagreement"):
        if must not in reasons:
            A(f"- `{must}`: 0 occurrences in this run.")
    A("")

    # ---- 2. pre-gate agreement
    pop = [r for r in audit if r["verifier"] and r["verifier"]["carry"]["ok"]
           and len(r["verifier"]["carry"]["digits"]) == r["n_dials"]]
    survivors = [r for r in audit if not r["stage1_reason"]]
    A("## 2. Pre-gate verifier agreement with ground truth\n")
    A("Population: candidates that passed the stage-1 determinacy rules and for which the carry-aware "
      "verifier returned a reading with `ok` status. The agreement gate has not been applied, so this "
      "is the verifier's raw accuracy. All three readers use the same pointer measurement on the same pixels.\n")
    for s in SLICES:
        sp = [r for r in pop if r["slice"] == s]
        A(f"**{s}**: n = {len(sp)} images\n")
        trows = []
        for key, name in READERS:
            full = sum(r["verifier"][key]["digits"] == r["truth_digits"] for r in sp)
            dig_k = sum(a == b for r in sp for a, b in zip(r["verifier"][key]["digits"], r["truth_digits"]))
            dig_n = sum(len(r["truth_digits"]) for r in sp)
            trows.append([name, fmt_rate(full, len(sp)), fmt_rate(dig_k, dig_n)])
        A(_table(["reader", "full reading", "per-dial digit"], trows) + "\n")
    sv = {s: [r for r in survivors if r["slice"] == s] for s in SLICES}
    e2e = []
    for s in SLICES:
        ok = sum(1 for r in sv[s] if r["verifier"] and r["verifier"]["carry"]["ok"]
                 and r["verifier"]["carry"]["digits"] == r["truth_digits"])
        e2e.append([s, fmt_rate(ok, len(sv[s]))])
    A("End-to-end (stricter): stage-1 survivors where the carry-aware reader returned an `ok` reading AND it "
      "matched truth. Verifier-side rejections count as misses here.\n")
    A(_table(["slice", "carry-aware, end to end"], e2e) + "\n")

    # ---- 3. angle error
    A("## 3. Needle angle error (measured vs true pointer angle)\n")
    arows = []
    for s in (*SLICES, "all"):
        errs = [x for r in audit if (s == "all" or r["slice"] == s) and r["angle_err_deg"] for x in r["angle_err_deg"]]
        if errs:
            arows.append([s, len(errs), f"{np.mean(errs):.3f}", f"{np.percentile(errs, 95):.3f}", f"{np.max(errs):.3f}"])
    A(_table(["slice", "dials measured", "mean (deg)", "p95 (deg)", "max (deg)"], arows))
    A("\nOne digit step is 36 degrees, so the decision boundary lies 18 degrees from a digit centre.\n")

    # ---- 4. carry sensitivity proof
    A("## 4. Is the carry-boundary slice really carry-sensitive?\n")
    bp = [r for r in pop if r["slice"] == "carry_boundary"]
    full = {k: sum(r["verifier"][k]["digits"] == r["truth_digits"] for r in bp) for k, _ in READERS}
    bd = {k: sum(r["verifier"][k]["digits"][r["boundary_dial"]] == r["truth_digits"][r["boundary_dial"]] for r in bp)
          for k, _ in READERS}
    brow = [[name, fmt_rate(full[k], len(bp)), fmt_rate(bd[k], len(bp))] for k, name in READERS]
    A(_table(["reader", "full reading", "digit on the boundary dial"], brow) + "\n")
    np_ = [r for r in pop if r["slice"] == "normal"]
    nfull = sum(r["verifier"]["naive"]["digits"] == r["truth_digits"] for r in np_)
    nr_n = 1 - nfull / max(1, len(np_))
    nr_b = 1 - full["naive"] / max(1, len(bp))
    naive_bad_b = len(bp) - full["naive"]
    A(f"Naive-reader full-reading error rate: {100 * nr_n:.1f}% on the normal slice "
      f"({len(np_) - nfull}/{len(np_)}) and {100 * nr_b:.1f}% on the boundary slice "
      f"({naive_bad_b}/{len(bp)}). Naive errors also occur on the normal slice, where V is "
      "not chosen to sit near a carry.\n")
    raw_bad = [r for r in pop if r["verifier"]["carry_raw"]["digits"] != r["truth_digits"]]
    raw_by_k: dict = {}
    for r in raw_bad:
        for k, (a, b) in enumerate(zip(r["verifier"]["carry_raw"]["digits"], r["truth_digits"])):
            if a != b:
                raw_by_k[k] = raw_by_k.get(k, 0) + 1
    raw_k_txt = ", ".join(f"k={k}: {c}" for k, c in sorted(raw_by_k.items())) or "none"
    A(f"The raw-pointer carry rule failed on {len(raw_bad)} images over both slices "
      f"({sum(r['slice'] == 'carry_boundary' for r in raw_bad)} boundary, "
      f"{sum(r['slice'] == 'normal' for r in raw_bad)} normal). Wrong digits by dial: {raw_k_txt}. "
      "Dial k=1 cannot fail this way because the units pointer has no offset and never wraps; failures at "
      "k >= 2 come from a lower pointer that crossed 12 o'clock (spec section 5).\n")
    gap = (full["carry"] - full["naive"]) / len(bp) if bp else 0.0
    passed = bool(bp) and gap >= CARRY_SENSITIVE_GAP and full["carry"] / len(bp) >= 0.99
    A(f"**Check** (carry-aware minus naive full-reading agreement on the boundary slice must be at least "
      f"{int(100 * CARRY_SENSITIVE_GAP)} points and carry-aware must be at least 99%): gap = {100 * gap:.1f} points, "
      f"carry-aware = {100 * full['carry'] / max(1, len(bp)):.1f}%. Result: **{'PASS' if passed else 'FAIL'}**.\n")

    # ---- 5. disagreements and verifier-side rejections
    A("## 5. Disagreements and verifier-side rejections\n")
    dis = [r for r in audit if r["reason"] == "verifier_disagreement"]
    if dis:
        A(_table(["image id", "slice", "truth digits (k=0 first)", "verifier digits", "cause"],
                 [[r["candidate_id"], r["slice"], r["truth_digits"], r["verifier"]["carry"]["digits"], r["cause"]]
                  for r in dis]) + "\n")
    else:
        A("Verifier-vs-truth disagreements (gate rejections): **none**.\n")
    vrej = [r for r in ledger if r["stage"] == 2 and r["reason"] != "verifier_disagreement"]
    if vrej:
        A("Verifier-side rejections (the verifier refused to read; image kept in `rejected/`):\n")
        by_id = {r["candidate_id"]: r for r in audit}
        rows_v = []
        for r in vrej:
            a = by_id[r["candidate_id"]]
            e0 = a["e_true"][0]
            true_m = min(e0 % 1, 1 - e0 % 1)
            ms = a["verifier"]["carry"]["margins"]
            rows_v.append([r["candidate_id"], r["slice"], r["reason"], f"{true_m:.3f}",
                           f"{ms[0]:.3f}" if ms else "n/a"])
        A(_table(["image id", "slice", "reason", "true units margin", "measured units margin"], rows_v) + "\n")
        A(f"The units-dial rule rejects below {0.12}. These images passed it on the true parameters and "
          "failed it on the measured pointer, so the verifier refused them. Both margins are listed.\n")
    else:
        A("Verifier-side rejections (verifier refused to read): **none**.\n")
    if ver is not None:
        A(f"Re-verification of the written dataset from disk (`verify` command): carry-aware agreement "
          f"{ver['carry_agree']}/{ver['n']}, SHA-256 mismatches {ver['sha256_mismatches']}.\n")

    # ---- 6. examples
    A("## 6. Example images\n")
    assets = out.parent / "phase1_assets"
    assets.mkdir(parents=True, exist_ok=True)
    accepted = [r for r in audit if r["status"] == "accepted"]
    normal = [r for r in accepted if r["slice"] == "normal"][:2]
    bound = [r for r in accepted if r["slice"] == "carry_boundary"
             and r["verifier"]["naive"]["digits"] != r["truth_digits"]][:2]
    for r in normal + bound:
        shutil.copyfile(ds / r["image_path"], assets / f"{r['candidate_id']}.png")
        k = keys[r["candidate_id"]]
        v = r["verifier"]
        A(f"### {r['slice']}: `{r['candidate_id']}`\n")
        A(f"![{r['candidate_id']}](phase1_assets/{r['candidate_id']}.png)\n")
        extra = f", boundary dial k={r['boundary_dial']} ({r['boundary_side']})" if r["boundary_dial"] >= 0 else ""
        if extra:
            A(f"Designed carry boundary{extra}.\n")
        A(_table(["", "value", "digits (k=0 first)"],
                 [["ground truth", k["R"], k["d"]], ["carry-aware reader", v["carry"]["value"], v["carry"]["digits"]],
                  ["naive reader", v["naive"]["value"], v["naive"]["digits"]],
                  ["pointer positions e_k (true)", "", [round(x, 2) for x in k["e_true"]]]]) + "\n")
    if len(bound) < 2:
        A(f"Only {len(bound)} accepted boundary image(s) with a naive-reader error were available.\n")

    # ---- 7. findings
    A("## 7. Phase 1 findings and limitations\n")
    A("### Findings (generated from the numbers above)\n")
    n_all = len(pop)
    ok_all = sum(r["verifier"]["carry"]["digits"] == r["truth_digits"] for r in pop)
    A(f"- The carry-aware verifier matched the true digits on {fmt_rate(ok_all, n_all)} of readable, "
      "determinate images (pre-gate).")
    A(f"- On the boundary slice the naive reader matched {fmt_rate(full['naive'], len(bp))} and the carry-aware "
      f"reader {fmt_rate(full['carry'], len(bp))}. The carry check is {'PASS' if passed else 'FAIL'}.")
    A(f"- The reader that applies the carry rule to the raw lower pointer matched {fmt_rate(full['carry_raw'], len(bp))} "
      "on the boundary slice. It is the literal formula from the spec. Compare with the resolved form to see "
      "the wrap effect.")
    n_s1 = sum(1 for r in ledger if r["stage"] == 1)
    n_s2 = sum(1 for r in ledger if r["stage"] == 2)
    A(f"- Rejections: {n_s1} by the determinacy rules on true parameters (stage 1) and {n_s2} by the verifier "
      f"on pixels (stage 2). Stage-1 survivors read end to end: "
      f"{sum(1 for r in survivors if r['status'] == 'accepted')}/{len(survivors)}.")
    A(f"- The raw-pointer carry rule made digit errors at dials: {raw_k_txt}.")
    A(f"- Rejection rate {100 * summary['n_rejected'] / max(1, len(audit)):.1f}% "
      f"({summary['n_rejected']}/{len(audit)}); reasons: {summary['reject_reasons'] or 'none'}.")
    A("")
    A("### Limitations\n")
    A("- All images are clean synthetic renders. No glare, blur, tilt or clutter yet (Phase 2).")
    A("- The verifier assumes the spec's direction convention (rightmost dial clockwise, alternating). It does "
      "not read the digit labels, so a meter that breaks the convention would be misread.")
    A("- Dial localisation uses Hough circles plus edge support and an equal-pitch assumption. It was tuned on "
      "dev seeds (100-999). Held-out seeds (7000-7999) were not used for tuning.")
    A("- The needle must contrast with the dial face (colour distance threshold in BGR). Low-contrast needles "
      "would be missed.")
    A("- The boundary slice is designed by the generator. Its rate of occurrence in real meters is not "
      "estimated here.")
    A("- The stage-1 `margin_too_small` rule cannot fire on generator output when offsets obey their limits "
      "(margin is 0.5 - |delta| >= 0.2). It remains as a guard.")
    A("- Q2 on boundary images always asks about the boundary dial. Q2 position on normal images is uniform.")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
