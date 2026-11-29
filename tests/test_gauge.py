import ast
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from dialtrust.pipeline import generate_gauges
from dialtrust.renderer.gauge import render_gauge
from dialtrust.renderer.params import GaugeParams, sample_gauge_params
from dialtrust.verifier import scale as vscale
from dialtrust.verifier.gauge_reader import read_gauge

ROOT = Path(__file__).resolve().parent.parent


def test_renderer_is_deterministic():
    p = sample_gauge_params(1, 0)
    assert np.array_equal(render_gauge(p), render_gauge(p))


def test_seed_changes_image():
    assert not np.array_equal(render_gauge(sample_gauge_params(1, 0)), render_gauge(sample_gauge_params(2, 0)))


def test_fraction_mapping_matches_between_renderer_and_verifier():
    for i in range(30):
        p = sample_gauge_params(3, i)
        assert abs(p.fraction() - vscale.value_to_fraction(p.value, p.scale_spec())) < 1e-9
        assert abs(vscale.fraction_to_value(p.fraction(), p.scale_spec()) - p.value) < 1e-6 * max(1, abs(p.value))


def test_truth_values_inside_scale():
    for i in range(60):
        p = sample_gauge_params(5, i)
        assert -1e-9 <= p.fraction() <= 1 + 1e-9


def test_verifier_does_not_import_renderer():
    for f in (ROOT / "dialtrust" / "verifier").glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [("." * node.level) + (node.module or "")]
            for n in names:
                assert "renderer" not in n, f"{f.name} imports {n}"


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    out = tmp_path_factory.mktemp("ds")
    summary = generate_gauges(45, 11, out)
    return out, summary


def test_verifier_agreement_rate(dataset):
    out, s = dataset
    # Rejections allowed only for determinacy reasons, never for disagreement.
    assert s["n_accepted"] + s["n_rejected"] == s["n_generated"]
    assert s["reject_reasons"].get("reading_disagrees", 0) == 0
    assert s["n_accepted"] / s["n_generated"] >= 0.95
    assert s["max_fraction_error_accepted"] <= 0.008
    assert set(s["accepted_by_scale_type"]) == {"linear", "log", "dual"}


def test_ledger_has_reason_for_every_rejection(dataset):
    out, _ = dataset
    for line in (out / "rejections.jsonl").read_text().splitlines():
        assert json.loads(line)["reject_reason"]


def test_verifier_detects_wrong_truth():
    """Negative test: a render of value A must not agree with truth B."""
    p = sample_gauge_params(11, 0)  # linear
    other = dataclasses.replace(p, value=p.vmin + (p.vmax - p.vmin) * (0.25 if p.fraction() > 0.5 else 0.75))
    rd = read_gauge(render_gauge(p), p.scale_spec())
    assert rd.ok
    assert vscale.agrees(p.value, rd.value, p.scale_spec())[0]
    assert not vscale.agrees(other.value, rd.value, p.scale_spec())[0]


def test_needle_on_stop_is_rejected():
    p = GaugeParams(0.0, "linear", 0.0, 10.0, "bar", seed=4)
    rd = read_gauge(render_gauge(p), p.scale_spec())
    assert not rd.ok and rd.reason == "at_scale_limit"


def test_blank_image_rejected():
    rd = read_gauge(np.full((512, 512, 3), 200, np.uint8), {"scale_type": "linear", "vmin": 0, "vmax": 1})
    assert not rd.ok and rd.reason
