"""Phase 4 report: taxonomy, heatmap, calibration, billing. All numbers from phase4 output files."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

from ..meter_pipeline import read_jsonl
from ..perturb.ops import FACTORS, LEVELS
from ..scoring.calibration import HIGH_CONF
from ..scoring.stats import MIN_CELL_N, fmt_rate
from ..scoring.taxonomy import CLASSES

FACTOR_ORDER = ["none"] + list(FACTORS)
LEVEL_ORDER = [0, 1, 2, 3]


def _table(header, rows):
    out = ["| " + " | ".join(str(h) for h in header) + " |",
           "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def _b64png(fig) -> str:
    import base64, io
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=110)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def _heatmap_chart(heatmap: dict, model_id: str, factors=FACTOR_ORDER, levels=LEVEL_ORDER) -> str:
    cells = heatmap.get(model_id, {})
    data, annot, low_n_mask = [], [], []
    for f in factors:
        row_d, row_a, row_m = [], [], []
        lvs = [0] if f == "none" else [1, 2, 3]
        for lv in lvs:
            key = f"{f}|{lv}"
            c = cells.get(key)
            if c and c.get("n", 0) > 0:
                acc = c["accuracy"] if c["accuracy"] is not None else 0.0
                row_d.append(acc)
                row_a.append(f"{c['correct']}/{c['n']}")
                row_m.append(c.get("low_n", False))
            else:
                row_d.append(float("nan"))
                row_a.append("")
                row_m.append(False)
        data.append(row_d)
        annot.append(row_a)
        low_n_mask.append(row_m)

    ncols = max(len(r) for r in data)
    # pad rows that only have one column (the "none" row)
    for i in range(len(data)):
        while len(data[i]) < ncols:
            data[i].append(float("nan"))
            annot[i].append("")
            low_n_mask[i].append(False)

    mat = np.array(data, dtype=float)
    cmap = matplotlib.colormaps.get_cmap("RdYlGn").with_extremes(bad="lightgray")

    fig, ax = plt.subplots(figsize=(max(5, ncols * 1.6), max(4, len(factors) * 0.55)))
    im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(ncols))
    ax.set_xticklabels([f"L{l}" for l in (["0"] + [str(l) for l in LEVELS])[:ncols]], fontsize=9)
    ax.set_yticks(range(len(factors)))
    ax.set_yticklabels([f.replace("_", " ") for f in factors], fontsize=9)
    for i in range(len(factors)):
        for j in range(ncols):
            if annot[i][j]:
                txt = annot[i][j] + ("†" if low_n_mask[i][j] else "")
                v = mat[i, j]
                col = "white" if (not math.isnan(v) and v < 0.4) else "black"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color=col)
    plt.colorbar(im, ax=ax, label="accuracy")
    ax.set_title(f"Accuracy heatmap — {model_id}  († = n < {MIN_CELL_N})", fontsize=10)
    fig.tight_layout()
    return _b64png(fig)


def _calibration_chart(calib_data: dict, model_id: str) -> str:
    c = calib_data.get(model_id, {})
    bins = c.get("bins", [])
    if not bins:
        return ""
    xs = [b["mean_conf"] for b in bins]
    ys = [b["accuracy"] if b["accuracy"] is not None else 0.0 for b in bins]
    ns = [b["n"] for b in bins]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    colors = ["#e06c75" if n < MIN_CELL_N else "#61afef" for n in ns]
    bars = ax.bar(xs, ys, width=0.17, color=colors, alpha=0.85, label="accuracy per bin")
    for bar, n in zip(bars, ns):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"n={n}", ha="center", va="bottom", fontsize=7)
    ece_val = c.get("ece", float("nan"))
    hcw = c.get("high_conf_wrong", {})
    hcw_rate = hcw.get("rate_high_conf_wrong")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.15)
    ax.set_xlabel("Mean confidence in bin"); ax.set_ylabel("Accuracy")
    ax.set_title(f"Calibration — {model_id}\nECE={ece_val:.3f}  "
                 f"high-conf (≥{HIGH_CONF}) wrong={hcw_rate:.1%}" if hcw_rate is not None else
                 f"Calibration — {model_id}\nECE={ece_val:.3f}", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _b64png(fig)


def _taxonomy_chart(taxonomy: dict, model_id: str) -> str:
    tc = taxonomy.get(model_id, {})
    labels = [c for c in CLASSES if tc.get(c, 0) > 0]
    vals = [tc[c] for c in labels]
    if not vals:
        return ""
    colors = ["#98c379", "#abb2bf", "#e06c75", "#e5c07b", "#c678dd", "#56b6c2", "#61afef"]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(range(len(labels)), vals, color=colors[:len(labels)], alpha=0.9)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Count")
    ax.set_title(f"Error taxonomy — {model_id}", fontsize=10)
    fig.tight_layout()
    return _b64png(fig)


def write_phase4_report(phase4_dir: Path, out: Path, dataset: Path | None = None) -> None:
    phase4_dir, out = Path(phase4_dir), Path(out)
    summary  = json.loads((phase4_dir / "phase4_summary.json").read_text())
    heatmap  = json.loads((phase4_dir / "heatmap.json").read_text())
    calib    = json.loads((phase4_dir / "calibration.json").read_text())
    billing  = json.loads((phase4_dir / "billing.json").read_text())
    enriched = read_jsonl(phase4_dir / "enriched_results.jsonl")
    models   = summary["models"]

    L: list[str] = []
    A = L.append

    # ---- header
    A("# DialTrust Phase 4 report: scoring, taxonomy, calibration and billing\n")
    A(f"Models evaluated: {', '.join(f'`{m}`' for m in models)}. "
      f"Total result rows: {summary['n_rows']}. "
      "Every number is computed from `enriched_results.jsonl`, `heatmap.json`, "
      "`calibration.json` and `billing.json`.\n")

    # ---- 1. overall accuracy
    A("## 1. Overall accuracy (95% Wilson CI)\n")
    rows = []
    for mid in models:
        ov = heatmap[mid]["overall"]
        fam = {k: heatmap[mid].get(k) for k in ("A-Q1", "B-Q1", "B-Q2")}
        rows.append([mid,
                     fmt_rate(ov["correct"], ov["n"]),
                     fmt_rate(fam["A-Q1"]["correct"], fam["A-Q1"]["n"]) if fam["A-Q1"] else "n/a",
                     fmt_rate(fam["B-Q1"]["correct"], fam["B-Q1"]["n"]) if fam["B-Q1"] else "n/a",
                     fmt_rate(fam["B-Q2"]["correct"], fam["B-Q2"]["n"]) if fam["B-Q2"] else "n/a"])
    A(_table(["model", "all", "gauge Q1", "meter Q1", "meter Q2"], rows) + "\n")

    # ---- 2. error taxonomy
    A("## 2. Error taxonomy\n")
    A("Decision order: `correct` → `abstained` → `unit_scale` → `order_of_magnitude` "
      "→ `carry` → `rotation_direction` → `other`.\n")
    tax_rows = []
    for mid in models:
        tc = heatmap[mid].get("taxonomy_overall", {})
        total = sum(tc.values())
        wrong = total - tc.get("correct", 0)
        tax_rows.append([mid] + [tc.get(c, 0) for c in CLASSES] +
                        [f"{100 * tc.get('correct', 0) / max(1, total):.1f}%"])
    A(_table(["model"] + list(CLASSES) + ["accuracy"], tax_rows) + "\n")
    for mid in models:
        b64 = _taxonomy_chart(heatmap, mid)
        if b64:
            A(f"### Taxonomy — `{mid}`\n")
            A(f"![taxonomy {mid}](data:image/png;base64,{b64})\n")

    # ---- 3. accuracy heatmap
    A("## 3. Accuracy heatmap by factor × level\n")
    A("Cells show `correct / n`. † marks cells with n < "
      f"{MIN_CELL_N} (intervals are wide; treat with caution).\n")
    for mid in models:
        b64 = _heatmap_chart(heatmap, mid)
        A(f"### Heatmap — `{mid}`\n")
        A(f"![heatmap {mid}](data:image/png;base64,{b64})\n")
    # text table as well
    for mid in models:
        A(f"#### `{mid}` — factor × level (correct/n)\n")
        cells = heatmap[mid]
        t_rows = []
        for f in FACTOR_ORDER:
            lvs = [0] if f == "none" else [1, 2, 3]
            row = [f]
            for lv in lvs:
                c = cells.get(f"{f}|{lv}")
                if c and c.get("n", 0) > 0:
                    flag = "†" if c.get("low_n") else ""
                    row.append(f"{c['correct']}/{c['n']}{flag}")
                else:
                    row.append("-")
            while len(row) < 4:
                row.append("-")
            t_rows.append(row)
        A(_table(["factor", "L0/base", "L1", "L2", "L3"], t_rows) + "\n")

    # ---- 4. scale type breakdown (gauge)
    A("## 4. Gauge accuracy by scale type\n")
    st_rows = []
    for mid in models:
        row = [mid]
        for st in ("linear", "log", "dual"):
            c = heatmap[mid].get(f"scale_{st}")
            row.append(fmt_rate(c["correct"], c["n"]) if c else "n/a")
        st_rows.append(row)
    A(_table(["model", "linear", "log", "dual"], st_rows) + "\n")

    # ---- 5. calibration
    A("## 5. Confidence calibration\n")
    A(f"ECE = expected calibration error (weighted mean |accuracy − confidence|). "
      f"High-confidence threshold = {HIGH_CONF}.\n")
    cal_rows = []
    for mid in models:
        c = calib.get(mid, {})
        hcw = c.get("high_conf_wrong", {})
        n_hc = hcw.get("n_high_conf", 0)
        n_hcw = hcw.get("n_high_conf_wrong", 0)
        cal_rows.append([mid,
                         f"{c.get('ece', float('nan')):.4f}",
                         fmt_rate(n_hcw, n_hc)])
    A(_table(["model", "ECE", f"high-conf (≥{HIGH_CONF}) wrong"], cal_rows) + "\n")
    for mid in models:
        b64 = _calibration_chart(calib, mid)
        if b64:
            A(f"### Calibration — `{mid}`\n")
            A(f"![calibration {mid}](data:image/png;base64,{b64})\n")

    # ---- 6. billing
    A("## 6. Billing task (Q3 proxy)\n")
    A(f"The billing task uses {summary.get('n_rows', '?')} Q1 readings paired into "
      "meter image pairs. The true bill is computed from the true readings. "
      "The model's bill is computed from its Q1 readings on both images, so reading "
      "errors propagate into billing errors.\n")
    bill_rows = []
    for mid in models:
        b = billing.get(mid, {})
        n_p = b.get("n_pairs", 0)
        n_s = b.get("n_scored", 0)
        me_r = b.get("mean_error_rupees")
        me_p = b.get("mean_error_pct")
        mx_r = b.get("max_error_rupees")
        bill_rows.append([mid, n_p, n_s,
                          f"₹{me_r:.2f}" if me_r is not None else "n/a",
                          f"₹{mx_r:.2f}" if mx_r is not None else "n/a",
                          f"{me_p:.1f}%" if me_p is not None else "n/a"])
    A(_table(["model", "pairs", "scored", "mean error (₹)", "max error (₹)", "mean error (%)"],
             bill_rows) + "\n")
    # worst pair per model
    for mid in models:
        b = billing.get(mid, {})
        pairs = [p for p in b.get("pairs", []) if p.get("error_rupees") is not None]
        if pairs:
            worst = max(pairs, key=lambda p: p["error_rupees"])
            A(f"- `{mid}` worst pair: prev={worst['prev_id'][:8]}… "
              f"curr={worst['curr_id'][:8]}… "
              f"true bill=₹{worst['bill_true']:.2f}, "
              f"model bill=₹{worst.get('bill_model', '?')}, "
              f"error=₹{worst['error_rupees']:.2f} ({worst['error_pct']:.1f}%)")
    A("")

    # ---- 7. findings
    A("## 7. Findings (generated from the data)\n")
    # find best and worst factor cell for classical_cv
    cv_cells = {k: v for k, v in heatmap.get("classical_cv", {}).items()
                if "|" in k and v.get("n", 0) >= MIN_CELL_N}
    if cv_cells:
        best_k  = max(cv_cells, key=lambda k: cv_cells[k]["accuracy"] or 0)
        worst_k = min(cv_cells, key=lambda k: cv_cells[k]["accuracy"] if cv_cells[k]["accuracy"] is not None else 1)
        bc, wc  = cv_cells[best_k], cv_cells[worst_k]
        A(f"- Classical CV performs best on `{best_k.replace('|', ' level ')}` "
          f"({bc['correct']}/{bc['n']} = {100*bc['accuracy']:.0f}%) "
          f"and worst on `{worst_k.replace('|', ' level ')}` "
          f"({wc['correct']}/{wc['n']} = {100*wc['accuracy']:.0f}%).")

    for mid in models:
        tc = heatmap[mid].get("taxonomy_overall", {})
        total = sum(tc.values())
        wrong = total - tc.get("correct", 0)
        if wrong == 0:
            A(f"- `{mid}`: all {total} answers correct; no errors to classify.")
            continue
        dom = max((c for c in CLASSES if c != "correct"), key=lambda c: tc.get(c, 0))
        A(f"- `{mid}`: {wrong} wrong answers; dominant error class is `{dom}` "
          f"({tc.get(dom, 0)}/{wrong} of errors, "
          f"{100 * tc.get(dom, 0) / max(1, wrong):.0f}%).")
        c = calib.get(mid, {})
        hcw = c.get("high_conf_wrong", {})
        n_hc = hcw.get("n_high_conf", 0)
        n_hcw = hcw.get("n_high_conf_wrong", 0)
        if n_hc > 0:
            A(f"  - {n_hcw}/{n_hc} high-confidence answers (confidence ≥ {HIGH_CONF}) are wrong. "
              f"ECE = {c.get('ece', float('nan')):.3f}.")

    A("")
    A("## 8. Limitations\n")
    A("- Only baseline models (oracle, random, classical CV) have been evaluated. "
      "No multimodal API model has run. The taxonomy and calibration sections will be "
      "most informative once API-model results are added.")
    A("- The billing task uses Q1 readings for both images. If a model returns Q1 "
      "differently depending on context, the propagated error may be larger or smaller "
      "than a dedicated Q3 prompt would give.")
    A("- Calibration bins with n < "
      f"{MIN_CELL_N} are flagged. "
      "The random model's confidence is uniform noise, so its calibration chart is not meaningful.")
    A("- Carry and rotation-direction taxonomy classes require the answer key's `e_true`, "
      "`naive_digits` and `mirror_digits` fields. They are populated only for Family B images.")

    # ---- write
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
