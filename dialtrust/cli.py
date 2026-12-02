from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dataset_pipeline import generate_dataset
from .meter_pipeline import generate_meters, split_of, verify_dataset
from .pipeline import generate_gauges


def _run_evaluate(a) -> int:
    from .evaluate import RequestCapExceeded, evaluate
    from .models.api import ApiError, MissingApiKey, ReplayMiss
    from .selftest import SelfTestFailure
    params = json.loads(a.params_json) if a.params_json else None
    try:
        s = evaluate(a.dataset, a.models, a.out, a.cache, a.replay, a.max_requests, a.limit, params, a.min_items, a.min_clean)
    except SelfTestFailure as e:
        bar = "=" * 72
        print(f"{bar}\n{e}\n{bar}")
        return 2
    except MissingApiKey as e:
        print(f"MISSING API KEY: {e}")
        return 3
    except ReplayMiss as e:
        print(f"REPLAY MISS: {e}")
        return 4
    except RequestCapExceeded as e:
        print(f"REQUEST CAP: {e}")
        return 5
    except ApiError as e:
        print(f"API ERROR: {e}  (responses already received are cached; rerun to resume)")
        return 6
    for mid, m in s["models"].items():
        o = m["overall"]
        n, acc = o["n"], o["accuracy"]
        print(f"{mid:34s} n={n:4d} accuracy={acc:.3f}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="dialtrust")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen-gauges", help="Phase 0: generate Family A gauges and verify them")
    g.add_argument("--n", type=int, default=30)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--out", type=Path, default=Path("datasets/phase0"))
    m = sub.add_parser("gen-meters", help="Phase 1: generate Family B meters, verify, write dataset")
    m.add_argument("--n", type=int, default=300, help="number of candidates")
    m.add_argument("--boundary-share", type=float, default=0.3)
    m.add_argument("--seed", type=int, default=7)
    m.add_argument("--out", type=Path, default=Path("datasets/meters_v1"))
    d = sub.add_parser("gen-dataset", help="Phase 2: base images plus single-factor twins, manifest, dedupe")
    d.add_argument("--n-gauges", type=int, default=3)
    d.add_argument("--n-meters", type=int, default=3)
    d.add_argument("--seed", type=int, default=7101)
    d.add_argument("--out", type=Path, default=Path("datasets/perturbed_v1"))
    v = sub.add_parser("verify", help="Re-read an existing meter dataset from pixels and compare with its key")
    v.add_argument("--dataset", type=Path, required=True)
    v.add_argument("--min-agreement", type=float, default=0.99)
    e = sub.add_parser("evaluate", help="Phase 3: self-test gate, then grade baselines and any API models")
    e.add_argument("--dataset", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--models", nargs="*", default=[], help="API models as provider:model (keys from env vars)")
    e.add_argument("--cache", type=Path, default=Path("cache"))
    e.add_argument("--replay", action="store_true", help="use recorded responses only; no keys, no network")
    e.add_argument("--max-requests", type=int, default=600, help="refuse to start if more uncached API calls are needed")
    e.add_argument("--limit", type=int, default=None, help="grade only the first N questions")
    e.add_argument("--params-json", type=str, default=None, help="override API sampling params, as JSON")
    e.add_argument("--min-items", type=int, default=50)
    e.add_argument("--min-clean", type=int, default=10, help="clean questions needed for the classical-CV floor check")
    s4 = sub.add_parser("score-phase4", help="Phase 4: taxonomy, heatmap, calibration, billing")
    s4.add_argument("--results", type=Path, required=True, help="directory written by `evaluate`")
    s4.add_argument("--dataset", type=Path, required=True)
    s4.add_argument("--out", type=Path, default=None, help="output dir (defaults to --results)")
    r4 = sub.add_parser("report-phase4", help="Phase 4: write Markdown report with charts")
    r4.add_argument("--phase4-dir", type=Path, required=True)
    r4.add_argument("--dataset", type=Path, required=True)
    r4.add_argument("--out", type=Path, default=Path("reports/phase4_report.md"))
    r3 = sub.add_parser("report-phase3", help="Write the Phase 3 harness report")
    r3.add_argument("--results", type=Path, nargs="+", required=True, help="result directories from `evaluate`")
    r3.add_argument("--out", type=Path, default=Path("reports/phase3_report.md"))
    r2 = sub.add_parser("report-phase2", help="Write the Phase 2 perturbation report")
    r2.add_argument("--dataset", type=Path, required=True)
    r2.add_argument("--out", type=Path, default=Path("reports/phase2_report.md"))
    r2.add_argument("--allow-non-heldout", action="store_true")
    r = sub.add_parser("report-phase1", help="Write the Phase 1 validation report")
    r.add_argument("--dataset", type=Path, required=True)
    r.add_argument("--out", type=Path, default=Path("reports/phase1_report.md"))
    r.add_argument("--allow-non-heldout", action="store_true",
                   help="permit a dev/scratch dataset (report is then labelled NOT HELD-OUT)")
    a = ap.parse_args(argv)
    if a.cmd == "gen-gauges":
        print(json.dumps(generate_gauges(a.n, a.seed, a.out), indent=2, sort_keys=True))
    elif a.cmd == "gen-meters":
        print(f"split={split_of(a.seed)}")
        print(json.dumps(generate_meters(a.n, a.boundary_share, a.seed, a.out), indent=2, sort_keys=True))
    elif a.cmd == "gen-dataset":
        print(f"split={split_of(a.seed)}")
        print(json.dumps(generate_dataset(a.n_gauges, a.n_meters, a.seed, a.out), indent=2, sort_keys=True))
    elif a.cmd == "verify":
        s = verify_dataset(a.dataset)
        print(json.dumps(s, indent=2, sort_keys=True))
        if s["sha256_mismatches"] or (s["carry_agreement"] or 0) < a.min_agreement:
            print("VERIFY FAILED")
            return 2
    elif a.cmd == "evaluate":
        return _run_evaluate(a)
    elif a.cmd == "score-phase4":
        from .scoring.phase4 import run_phase4
        s = run_phase4(a.results, a.dataset, a.out)
        print(json.dumps(s, indent=2, sort_keys=True))
    elif a.cmd == "report-phase4":
        from .report.phase4 import write_phase4_report
        write_phase4_report(a.phase4_dir, a.out, a.dataset)
        print(f"wrote {a.out}")
    elif a.cmd == "report-phase3":
        from .report.phase3 import write_phase3_report
        write_phase3_report(a.results, a.out)
        print(f"wrote {a.out}")
    elif a.cmd == "report-phase2":
        from .report.phase2 import write_phase2_report
        write_phase2_report(a.dataset, a.out, a.allow_non_heldout)
        print(f"wrote {a.out}")
    elif a.cmd == "report-phase1":
        from .report.phase1 import write_phase1_report
        write_phase1_report(a.dataset, a.out, a.allow_non_heldout)
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
