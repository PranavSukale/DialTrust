from __future__ import annotations

import argparse
import json
from pathlib import Path

from .meter_pipeline import generate_meters, split_of, verify_dataset
from .pipeline import generate_gauges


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
    v = sub.add_parser("verify", help="Re-read an existing meter dataset from pixels and compare with its key")
    v.add_argument("--dataset", type=Path, required=True)
    v.add_argument("--min-agreement", type=float, default=0.99)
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
    elif a.cmd == "verify":
        s = verify_dataset(a.dataset)
        print(json.dumps(s, indent=2, sort_keys=True))
        if s["sha256_mismatches"] or (s["carry_agreement"] or 0) < a.min_agreement:
            print("VERIFY FAILED")
            return 2
    elif a.cmd == "report-phase1":
        from .report.phase1 import write_phase1_report
        write_phase1_report(a.dataset, a.out, a.allow_non_heldout)
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
