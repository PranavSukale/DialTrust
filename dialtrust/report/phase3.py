"""Phase 3 report: self-test results, baseline accuracy, declared models. Computed from results directories."""
from __future__ import annotations

import json
from pathlib import Path

from ..scoring.stats import fmt_rate


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def write_phase3_report(result_dirs: list, out: Path) -> None:
    out = Path(out)
    L: list[str] = []
    A = L.append
    A("# DialTrust Phase 3 report: model harness, baselines and self-test\n")
    A("Every number is read from `selftest.json` and `summary.json` written by `dialtrust.cli evaluate`.\n")
    declared = {}
    for d in map(Path, result_dirs):
        checks = json.loads((d / "selftest.json").read_text(encoding="utf-8"))
        summ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        A(f"## Run `{d.name}`: dataset `{summ['dataset']}`, {summ['n_questions']} questions\n")
        A("### Harness self-test (runs before any model is graded)\n")
        A(_table(["check", "result", "detail"], [[c["name"], "PASS" if c["passed"] else "**FAIL**", c["detail"]] for c in checks]) + "\n")
        A(f"Gate result: **{'PASS' if all(c['passed'] for c in checks) else 'FAIL'}**.\n")
        A("### Model accuracy (95% Wilson interval)\n")
        rows = []
        for mid, m in summ["models"].items():
            o = m["overall"]
            fam = m["by_family_type"]
            rows.append([mid, m["kind"], fmt_rate(o["correct"], o["n"]),
                         *[fmt_rate(fam[k]["correct"], fam[k]["n"]) if k in fam else "n/a" for k in ("A-Q1", "B-Q1", "B-Q2")],
                         f"{100 * m['valid_json_rate']:.1f}%", f"{100 * m['abstain_rate']:.1f}%"])
            declared[mid] = m["kind"]
        A(_table(["model", "kind", "all questions", "gauge Q1", "meter Q1", "meter Q2", "valid JSON", "abstained"], rows) + "\n")
        cv = summ["models"].get("classical_cv", {}).get("by_factor_level", {})
        if cv:
            A("### Classical CV baseline by factor and level (correct / n)\n")

            def cell(f, lv):
                c = cv.get(f"{f}|{lv}")
                return f"{c['correct']}/{c['n']}" if c else "-"

            facs = sorted({k.split("|")[0] for k in cv})
            A(_table(["factor", "level 0 (base)", "level 1", "level 2", "level 3"],
                     [[f, cell(f, 0) if f == "none" else "-", *[("-" if f == "none" else cell(f, lv)) for lv in (1, 2, 3)]]
                      for f in facs]) + "\n")
    A("## Models declared\n")
    A(_table(["model id", "kind", "how its results were produced"],
             [[m, k, "computed locally, no key, no network" if k == "baseline" else "recorded API responses (cache)"]
              for m, k in declared.items()]) + "\n")
    A("See `docs/MODELS.md` for what each baseline is and is not allowed to see.\n")
    A("## Limitations\n")
    api = sorted(m for m, k in declared.items() if k == "api")
    if api:
        A(f"- API models in these results: {api}. Their responses come from the recorded cache; the adapters were "
          "written from public REST documentation and the code paths are tested against a fake transport.")
    else:
        A("- No multimodal API model has been run. No provider key was available, so the API adapters are verified "
          "against a fake transport only. They have not been exercised against the live services.")
    A("- `classical_cv` is told the printed scale spec and units, because it cannot read text. API models get only "
      "the image and the prompt.")
    A("- `random` draws uniformly from the answer space (scale range, dial count). Its chance rate is analytic, "
      "so the self-test is a check on the harness, not on any model.")
    A("- Scoring here is the minimal correctness rule. The error taxonomy, calibration and billing come in Phase 4.")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
