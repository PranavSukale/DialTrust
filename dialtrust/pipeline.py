"""Generate -> verify -> manifest / rejection ledger. This is the only place that
sees both the renderer and the verifier; the two never import each other."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2

from .renderer.gauge import render_gauge
from .renderer.params import sample_gauge_params
from .verifier.gauge_reader import read_gauge
from .verifier.scale import TOLERANCE_F, agrees


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def generate_gauges(n: int, seed: int, out: Path) -> dict:
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "rejected").mkdir(parents=True, exist_ok=True)
    accepted, rejected = [], []
    for i in range(n):
        p = sample_gauge_params(seed, i)
        iid = f"A-{seed:04d}-{i:04d}"
        img = render_gauge(p)
        spec = p.scale_spec()
        rd = read_gauge(img, spec)
        reason, err = rd.reason, None
        if rd.ok:
            ok, err = agrees(p.value, rd.value, spec)
            if not ok:
                reason = "reading_disagrees"
        accepted_flag = rd.ok and reason == ""
        sub = "images" if accepted_flag else "rejected"
        path = out / sub / f"{iid}.png"
        cv2.imwrite(str(path), img)
        rec = {
            "image_id": iid, "family": "A", "scale_type": p.scale_type, "units": p.units,
            "params": p.to_dict(), "truth_value": p.value,
            "image_path": f"{sub}/{iid}.png", "sha256": sha256_file(path),
            "verifier": {"value": rd.value, "fraction": rd.fraction, "needle_deg": rd.needle_deg,
                         "fraction_error": err, "diagnostics": {k: v for k, v in rd.diagnostics.items()
                                                                if k in ("pixels", "spread_deg", "components", "ticks", "sweep_deg")}},
        }
        if accepted_flag:
            accepted.append(rec)
        else:
            rec["reject_reason"] = reason
            rejected.append(rec)
    for name, rows in (("manifest.jsonl", accepted), ("rejections.jsonl", rejected)):
        with open(out / name, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
    errs = [r["verifier"]["fraction_error"] for r in accepted]
    summary = {
        "n_generated": n, "n_accepted": len(accepted), "n_rejected": len(rejected),
        "reject_reasons": dict(Counter(r["reject_reason"] for r in rejected)),
        "accepted_by_scale_type": dict(Counter(r["scale_type"] for r in accepted)),
        "tolerance_fraction": TOLERANCE_F,
        "max_fraction_error_accepted": max(errs) if errs else None,
        "mean_fraction_error_accepted": sum(errs) / len(errs) if errs else None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary
