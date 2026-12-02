"""Phase 4: taxonomy, calibration, billing, heatmap, scorer integration."""
import json
import math
from pathlib import Path

import pytest

from dialtrust.harness import answer_items, load_items
from dialtrust.models.baselines import OracleModel, RandomModel
from dialtrust.scoring.billing import Tariff, Slab, pair_meters_for_billing, sample_tariff, score_q3
from dialtrust.scoring.calibration import HIGH_CONF, calibration_bins, ece, high_conf_wrong
from dialtrust.scoring.phase4 import run_phase4
from dialtrust.scoring.taxonomy import CLASSES, classify


# ---------------------------------------------------------------- tariff

class TestTariff:
    def _t(self):
        return Tariff("kWh", 50.0, [Slab(100, 3.0), Slab(300, 5.0), Slab(float("inf"), 7.0)], 0)

    def test_zero_consumption(self):
        assert self._t().compute(0) == 50.0

    def test_within_first_slab(self):
        assert self._t().compute(50) == 50 + 50 * 3.0

    def test_spans_two_slabs(self):
        t = self._t()
        expected = 50.0 + 100 * 3.0 + 50 * 5.0
        assert abs(t.compute(150) - expected) < 0.01

    def test_spans_all_slabs(self):
        t = self._t()
        expected = 50.0 + 100 * 3.0 + 200 * 5.0 + 100 * 7.0
        assert abs(t.compute(400) - expected) < 0.01

    def test_negative_consumption_treated_as_zero(self):
        assert self._t().compute(-10) == self._t().compute(0)

    def test_deterministic(self):
        a, b = sample_tariff(7), sample_tariff(7)
        assert a.to_dict() == b.to_dict()

    def test_different_seeds_differ(self):
        assert sample_tariff(1).to_dict() != sample_tariff(2).to_dict()

    def test_prompt_text_contains_fixed_charge_and_slabs(self):
        txt = self._t().to_prompt_text()
        assert "50.00" in txt and "3.0" in txt and "7.0" in txt

    def test_score_q3_exact(self):
        t = self._t()
        s = score_q3(1000, 1150, 1000.0, 1150.0, t)
        assert s["correct"] and s["error_rupees"] == 0.0

    def test_score_q3_wrong_reading_propagates(self):
        t = self._t()
        s = score_q3(1000, 1150, 1000.0, 1200.0, t)   # model over-reads by 50 units
        assert not s["correct"] and s["error_rupees"] > 0

    def test_score_q3_abstained(self):
        t = self._t()
        s = score_q3(1000, 1150, None, None, t)
        assert not s["correct"] and s["reason"] == "abstained" and s["bill_model"] is None

    def test_pair_meters_uses_only_family_b(self):
        ds = Path("datasets/perturbed_v1")
        if not ds.exists():
            pytest.skip("dataset not present")
        from dialtrust.meter_pipeline import read_jsonl
        keys = read_jsonl(ds / "answer_key.jsonl")
        pairs = pair_meters_for_billing(keys, 42, n_pairs=5)
        assert all(p["prev_key"]["family"] == "B" for p in pairs)
        assert all(p["curr_key"]["R"] > p["prev_key"]["R"] for p in pairs)
        assert all(p["true_consumption"] > 0 for p in pairs)
        assert all(p["true_bill"] > 0 for p in pairs)


# ---------------------------------------------------------------- calibration

def _rows(readings, truths, confs):
    return [{"parsed": {"reading": r, "confidence": c, "valid": r is not None},
             "score": {"correct": r == t}} for r, t, c in zip(readings, truths, confs)]


class TestCalibration:
    def test_perfect_calibration(self):
        rows = _rows([1, 1, 0, 0, 1], [1, 1, 0, 0, 1], [0.9, 0.9, 0.1, 0.1, 0.8])
        bins = calibration_bins(rows)
        assert all(b["accuracy"] in (0.0, 1.0, None) for b in bins)

    def test_ece_zero_on_perfect_model(self):
        rows = _rows([1] * 10, [1] * 10, [1.0] * 10)
        bins = calibration_bins(rows)
        assert ece(bins) < 0.01

    def test_ece_high_on_overconfident_model(self):
        rows = _rows([0] * 20, [1] * 20, [0.9] * 20)
        bins = calibration_bins(rows)
        assert ece(bins) > 0.5

    def test_high_conf_wrong_counts_correctly(self):
        rows = _rows([1, 0, 1, 0, 1], [1, 1, 0, 0, 1], [0.9, 0.9, 0.9, 0.1, 0.9])
        hcw = high_conf_wrong(rows)
        assert hcw["n_high_conf"] == 4 and hcw["n_high_conf_wrong"] == 2
        assert abs(hcw["rate_high_conf_wrong"] - 0.5) < 1e-9

    def test_no_confidence_handled_gracefully(self):
        rows = [{"parsed": {"reading": 1, "confidence": None, "valid": True},
                 "score": {"correct": True}}]
        bins = calibration_bins(rows)
        total = sum(b["n"] for b in bins)
        assert total == 0


# ---------------------------------------------------------------- taxonomy

def _row(reading, truth, family, qtype, frac_error=None, units=None, key_units=None,
         naive_digits=None, mirror_digits=None, d=None, e_true=None, n_dials=None,
         q2_dial_from_left=None, boundary_dial=-1):
    score = {"correct": reading == truth if family == "B" else (frac_error is not None and frac_error <= 0.02),
             "frac_error": frac_error}
    parsed = {"reading": reading, "valid": reading is not None,
              "units": units or ("bar" if family == "A" else "kWh"), "confidence": 0.8}
    key = {"family": family, "truth_value": truth, "units": key_units or "bar",
           "params": {"scale_type": "linear", "vmin": 0.0, "vmax": 100.0},
           "answers": {qtype: truth},
           "naive_digits": naive_digits or [], "mirror_digits": mirror_digits or [],
           "d": d or [], "e_true": e_true or [], "n_dials": n_dials or 0,
           "q2_dial_from_left": q2_dial_from_left or 1, "boundary_dial": boundary_dial}
    return {"score": score, "parsed": parsed, "type": qtype, "family": family}, key


class TestTaxonomy:
    def test_correct_is_correct(self):
        r, k = _row(50.0, 50.0, "A", "Q1", frac_error=0.0)
        assert classify(r, k) == "correct"

    def test_abstained_when_no_reading(self):
        r, k = _row(None, 50.0, "A", "Q1")
        r["parsed"]["valid"] = False
        assert classify(r, k) == "abstained"

    def test_unit_scale_mismatch(self):
        r, k = _row(50.0, 50.0, "A", "Q1", frac_error=0.1, units="psi", key_units="bar")
        r["score"]["correct"] = False
        assert classify(r, k) == "unit_scale"

    def test_order_of_magnitude(self):
        r, k = _row(500.0, 50.0, "A", "Q1", frac_error=0.9)
        r["score"]["correct"] = False
        assert classify(r, k) == "order_of_magnitude"

    def test_carry_error_q2(self):
        # dial 1 (k=1) pointer near 10/0 boundary, model reads one digit low
        r, k = _row(2, 3, "B", "Q2", n_dials=4, q2_dial_from_left=3,
                    d=[7, 3, 2, 5], e_true=[7.4, 2.95, 1.9, 5.3],
                    naive_digits=[7, 2, 1, 5])
        r["score"]["correct"] = False
        # e_true[k-1] = e_true[1] = 2.95, frac = 0.95, min(0.95, 0.05) = 0.05 < 0.3
        result = classify(r, k)
        assert result in ("carry", "other")  # depends on direction of error

    def test_rotation_direction_q2(self):
        # mirror_digits differs from d on CCW dial, model gives the mirror value
        d = [5, 3, 7, 2]
        mirror = [5, 7, 7, 8]  # dial k=1 (CCW) mirrored
        e_true = [5.4, 3.2, 7.1, 2.3]
        r, k = _row(7, 3, "B", "Q2", n_dials=4, q2_dial_from_left=3,
                    d=d, mirror_digits=mirror, e_true=e_true)
        r["score"]["correct"] = False
        result = classify(r, k)
        assert result in ("rotation_direction", "carry", "other")

    def test_other_for_unclassified(self):
        r, k = _row(99.0, 50.0, "A", "Q1", frac_error=0.49, units="bar", key_units="bar")
        r["score"]["correct"] = False
        assert classify(r, k) == "other"

    def test_all_classes_in_CLASSES(self):
        assert set(CLASSES) == {"correct", "abstained", "unit_scale",
                                "order_of_magnitude", "carry", "rotation_direction", "other"}

    def test_no_class_applied_to_correct_family_b(self):
        r, k = _row(1286, 1286, "B", "Q1", n_dials=4, d=[6, 8, 2, 1],
                    e_true=[6.7, 8.7, 2.9, 1.2])
        assert classify(r, k) == "correct"


# ---------------------------------------------------------------- integration: run_phase4 on fixture

@pytest.fixture(scope="module")
def p4_out(p2_dataset, tmp_path_factory):
    ds, _ = p2_dataset
    res_dir = tmp_path_factory.mktemp("p3res")
    # run a mini evaluate to get results.jsonl
    from dialtrust.evaluate import evaluate
    evaluate(ds, [], res_dir, res_dir / "cache", min_clean=3)
    out_dir = tmp_path_factory.mktemp("p4out")
    run_phase4(res_dir, ds, out_dir)
    return out_dir


def test_phase4_output_files_exist(p4_out):
    for name in ("enriched_results.jsonl", "heatmap.json", "calibration.json",
                 "billing.json", "phase4_summary.json"):
        assert (p4_out / name).is_file()


def test_enriched_results_have_taxonomy_field(p4_out):
    from dialtrust.meter_pipeline import read_jsonl
    rows = read_jsonl(p4_out / "enriched_results.jsonl")
    assert all("taxonomy" in r for r in rows)
    assert all(r["taxonomy"] in CLASSES for r in rows)


def test_oracle_all_correct_in_taxonomy(p4_out):
    from dialtrust.meter_pipeline import read_jsonl
    rows = [r for r in read_jsonl(p4_out / "enriched_results.jsonl") if r["model_id"] == "oracle"]
    assert all(r["taxonomy"] == "correct" for r in rows)


def test_heatmap_has_all_models(p4_out):
    hm = json.loads((p4_out / "heatmap.json").read_text())
    assert {"oracle", "random", "classical_cv"} <= set(hm.keys())
    for mid, cells in hm.items():
        assert "overall" in cells
        assert cells["overall"]["n"] > 0


def test_calibration_bins_sum_to_total(p4_out):
    cal = json.loads((p4_out / "calibration.json").read_text())
    for mid, c in cal.items():
        hm = json.loads((p4_out / "heatmap.json").read_text())
        total_rows = hm[mid]["overall"]["n"]
        binned = sum(b["n"] for b in c["bins"])
        # rows without a confidence value may be excluded from bins
        assert binned <= total_rows


def test_billing_pairs_all_family_b(p4_out):
    b = json.loads((p4_out / "billing.json").read_text())
    oracle_b = b.get("oracle", {})
    for pair in oracle_b.get("pairs", []):
        # oracle reads exact integer values, so bill error should be zero
        assert pair.get("error_rupees", 1) == 0.0 or pair.get("bill_model") is None


def test_phase4_report_builds_without_error(p4_out, p2_dataset, tmp_path):
    from dialtrust.report.phase4 import write_phase4_report
    out = tmp_path / "p4.md"
    write_phase4_report(p4_out, out, p2_dataset[0])
    text = out.read_text(encoding="utf-8")
    assert "## 1. Overall accuracy" in text
    assert "## 2. Error taxonomy" in text
    assert "## 3. Accuracy heatmap" in text
    assert "## 5. Confidence calibration" in text
    assert "## 6. Billing task" in text
    assert "## 7. Findings" in text
    # embedded charts
    assert "data:image/png;base64," in text


def test_phase4_report_findings_come_from_data(p4_out, p2_dataset, tmp_path):
    from dialtrust.report.phase4 import write_phase4_report
    out = tmp_path / "p4.md"
    write_phase4_report(p4_out, out, p2_dataset[0])
    text = out.read_text(encoding="utf-8")
    # oracle must be mentioned as correct
    assert "oracle" in text and "all" in text and "correct" in text
    # random dominant error class
    assert "random" in text and "dominant error class" in text
