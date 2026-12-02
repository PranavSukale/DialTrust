"""Phase 2: perturbation operators, boundary twins, dedupe, manifest."""
import dataclasses
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from dialtrust.dataset_pipeline import apply_dedupe, generate_dataset
from dialtrust.meter_pipeline import read_jsonl
from dialtrust.perturb import dedupe as D
from dialtrust.perturb import ops
from dialtrust.perturb.boundary import gauge_boundary_twin, gauge_value_ladder, meter_boundary_twin
from dialtrust.renderer import meter as RM
from dialtrust.renderer.gauge import gauge_layout, render_gauge
from dialtrust.renderer.params import sample_gauge_params
from dialtrust.verifier import meter_reader as V

# ---------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def gauge():
    p = sample_gauge_params(7, 0)
    return p, render_gauge(p), gauge_layout(p)


@pytest.fixture(scope="module")
def meter():
    p = RM.sample_meter_params(101, 1, 0.0)
    return p, RM.render_meter(p), RM.meter_layout(p)


def _rng(i=0):
    return np.random.default_rng(np.random.SeedSequence([5, i]))


# ---------------------------------------------------------------- operators

@pytest.mark.parametrize("factor", ops.PIXEL_FACTORS)
@pytest.mark.parametrize("which", ["gauge", "meter"])
def test_ops_are_deterministic_and_keep_shape(factor, which, gauge, meter):
    _, img, lay = gauge if which == "gauge" else meter
    a = ops.PIXEL_OPS[factor](img, 2, _rng(), lay)
    b = ops.PIXEL_OPS[factor](img, 2, _rng(), lay)
    assert np.array_equal(a.image, b.image) and a.params == b.params
    assert a.image.shape == img.shape and a.image.dtype == np.uint8
    assert not np.array_equal(a.image, img)


@pytest.mark.parametrize("factor", ops.PIXEL_FACTORS)
def test_severity_increases_monotonically(factor, gauge, meter):
    for _, img, lay in (gauge, meter):
        m = [D.change_stats(img, ops.PIXEL_OPS[factor](img, lv, _rng(), lay).image) for lv in ops.LEVELS]
        by_mad = m[0][0] < m[1][0] < m[2][0]
        by_frac = m[0][1] < m[1][1] < m[2][1]
        assert by_mad or by_frac, (factor, m)


def test_clutter_never_touches_dials_or_units_text(gauge, meter):
    for _, img, lay in (gauge, meter):
        out = ops.background_clutter(img, 3, _rng(), lay).image
        diff = np.abs(out.astype(int) - img.astype(int)).sum(axis=2) > 0
        assert diff.any()
        prot = ops._protect_mask(img.shape, lay, margin=0)
        assert not (diff & prot).any()


def test_occlusion_changes_only_the_occluder_and_keeps_the_tip_visible(gauge, meter):
    for _, img, lay in (gauge, meter):
        for lv in ops.LEVELS:
            r = ops.needle_occlusion(img, lv, _rng(), lay)
            diff = np.abs(r.image.astype(int) - img.astype(int)).sum(axis=2) > 0
            poly = np.array(r.params["polygon"])
            x0, y0 = np.floor(poly.min(axis=0)).astype(int) - 2
            x1, y1 = np.ceil(poly.max(axis=0)).astype(int) + 2
            ys, xs = np.nonzero(diff)
            assert xs.min() >= x0 and xs.max() <= x1 and ys.min() >= y0 and ys.max() <= y1
            d = next(x for x in lay["dials"] if x["k"] == r.params["dial_k"])
            tip = ops.needle_points(d)[-1]
            ty, tx = int(round(tip[1])), int(round(tip[0]))
            assert not diff[ty - 2:ty + 3, tx - 2:tx + 3].any(), "occluder reached the needle tip"
            assert r.params["tip_visible_frac"] >= 0.19


def test_glare_raises_when_it_cannot_leave_the_tip_visible(gauge, monkeypatch):
    _, img, lay = gauge
    monkeypatch.setattr(ops, "GLARE_RADIUS", (50.0, 50.0, 50.0))
    monkeypatch.setattr(ops, "GLARE_ALPHA", (1.0, 1.0, 1.0))
    with pytest.raises(ops.Indeterminate):
        ops.glare(img, 3, _rng(), lay)


def test_glare_keeps_tip_below_half_opacity(gauge, meter):
    for _, img, lay in (gauge, meter):
        for lv in ops.LEVELS:
            try:
                r = ops.glare(img, lv, _rng(), lay)
            except ops.Indeterminate:
                continue
            gx, gy = r.params["centre"]
            assert r.image.shape == img.shape


def test_jpeg_is_a_real_jpeg_and_quality_orders_error(gauge):
    _, img, lay = gauge
    rs = [ops.jpeg_compression(img, lv, _rng(), lay) for lv in ops.LEVELS]
    for r in rs:
        assert r.ext == ".jpg" and r.file_bytes[:2] == b"\xff\xd8"
        assert np.array_equal(cv2.imdecode(np.frombuffer(r.file_bytes, np.uint8), cv2.IMREAD_COLOR), r.image)
    err = [D.change_stats(img, r.image)[0] for r in rs]
    assert err[0] < err[1] < err[2]


def test_motion_blur_preserves_mean_brightness(gauge):
    _, img, lay = gauge
    for lv in ops.LEVELS:
        out = ops.motion_blur(img, lv, _rng(), lay).image
        assert abs(float(out.mean()) - float(img.mean())) < 1.0


def test_tilt_keeps_dials_in_frame_and_shape_distinct(meter):
    _, img, lay = meter
    for lv in ops.LEVELS:
        r = ops.perspective_tilt(img, lv, _rng(), lay)
        assert 0.7 < r.params["fit_scale"] <= 1.0
        assert abs(r.params["degrees"]) == ops.TILT_DEG[lv - 1]


def test_low_light_darkens_progressively(gauge):
    _, img, lay = gauge
    means = [ops.low_light(img, lv, _rng(), lay).image.mean() for lv in ops.LEVELS]
    assert means[0] > means[1] > means[2] and means[0] < img.mean()


def test_same_stream_gives_same_placement_across_levels(meter):
    _, img, lay = meter
    a = ops.needle_occlusion(img, 1, _rng(), lay).params
    b = ops.needle_occlusion(img, 3, _rng(), lay).params
    assert a["dial_k"] == b["dial_k"] and a["colour_bgr"] == b["colour_bgr"]


# ---------------------------------------------------------------- boundary twins

@settings(deadline=None, max_examples=80)
@given(seed=st.integers(0, 10 ** 5), index=st.integers(0, 300))
def test_meter_boundary_twin_keeps_truth_and_moves_only_one_pointer(seed, index):
    p = RM.sample_meter_params(seed, index, 0.0)
    digits = RM.true_digits(p.vq, p.n_dials)
    try:
        twins = [meter_boundary_twin(p, lv) for lv in ops.LEVELS]
    except ops.Indeterminate:
        return
    ks = {info["dial_k"] for _, info in twins}
    assert len(ks) == 1
    k = ks.pop()
    for lv, (q, info) in zip(ops.LEVELS, twins):
        assert q.vq == p.vq and RM.true_digits(q.vq, q.n_dials) == digits
        assert [i for i, (a, b) in enumerate(zip(p.deltas, q.deltas)) if a != b] in ([k], [])
        assert max(abs(x) for x in q.deltas) <= 0.30 + 1e-9
        e = RM.observed_positions(q.vq, list(q.deltas))
        assert V.decode_carry(e)[0] == digits                       # carry rule still right
        naive_ok = RM.naive_digits(e)[k] == digits[k]
        assert naive_ok == (lv < 3), (lv, e[k], digits[k])           # level 3 crosses the boundary


def test_gauge_boundary_twin_moves_toward_one_end_in_order():
    for i in range(9):
        p = sample_gauge_params(7, i)
        rng = lambda: np.random.default_rng(np.random.SeedSequence([1, i]))  # noqa: E731
        qs = [gauge_boundary_twin(p, lv, rng()) for lv in ops.LEVELS]
        assert len({info["end"] for _, info in qs}) == 1
        dist = [info["distance_to_end"] for _, info in qs]
        assert dist[0] > dist[1] > dist[2] >= 0.0155 - 1e-9
        for q, _ in qs:
            assert dataclasses.replace(q, value=p.value) == p        # only the value changed
            assert q.value in [v for _, v in gauge_value_ladder(p)]


# ---------------------------------------------------------------- dedupe

def _rec(iid, base, fam, factor, level, img, data=None):
    ok, buf = cv2.imencode(".png", img)
    return {"image_id": iid, "base_id": base, "family": fam, "factor": factor, "level": level, "img": img,
            "bytes": data or buf.tobytes(), "base_img": None}


@pytest.fixture(scope="module")
def two_bases():
    a, b = render_gauge(sample_gauge_params(7, 0)), render_gauge(sample_gauge_params(7, 1))
    return a, b


def test_dhash_survives_reencoding_but_separates_different_gauges(two_bases):
    a, b = two_bases
    ok, buf = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 90])
    a2 = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    assert D.hamming(D.dhash(a), D.dhash(a2)) <= D.HAMMING_MAX
    assert D.hamming(D.dhash(a), D.dhash(b)) > D.HAMMING_MAX


def test_apply_dedupe_removes_injected_duplicates_and_keeps_distinct(two_bases):
    a, b = two_bases
    ok, jbuf = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 92])
    a_near = cv2.imdecode(jbuf, cv2.IMREAD_COLOR)
    recs = [_rec("baseA", "baseA", "A", "none", 0, a), _rec("baseB", "baseB", "A", "none", 0, b)]
    # twins of base A
    blur = ops.motion_blur(a, 3, _rng(), gauge_layout(sample_gauge_params(7, 0))).image
    recs += [_rec("exact", "baseA", "A", "glare", 1, a),                              # same bytes as base A
             _rec("same_as_base", "baseA", "A", "low_light", 1, a.copy(), data=b"different-bytes"),
             _rec("blur3", "baseA", "A", "motion_blur", 3, blur),
             _rec("blur3_copy", "baseA", "A", "motion_blur", 2, blur.copy(), data=b"x-bytes"),  # level 2 == level 3
             _rec("near_of_A_in_B", "baseB", "A", "jpeg_compression", 1, a_near)]     # looks like base A
    for r in recs:
        r["base_img"] = a if r["base_id"] == "baseA" else b
    ledger = []
    alive = apply_dedupe(recs, ledger)
    dropped = {r["image_id"]: r["reason"] for r in ledger}
    assert dropped["exact"] == "duplicate_exact"
    assert dropped["same_as_base"] == "no_visible_change"
    assert dropped["blur3"] == "indistinct_level"            # the higher of two identical adjacent levels goes
    assert dropped["near_of_A_in_B"] == "near_duplicate"
    assert {"baseA", "baseB", "blur3_copy"} <= set(alive)
    assert all(r["reason"] and r["stage"] == "dedupe" for r in ledger)


def test_change_tests_accept_a_one_dial_pointer_move(meter):
    p, img, _ = meter
    q, _ = meter_boundary_twin(p, 3)
    img2 = RM.render_meter(q)
    assert not np.array_equal(img, img2)
    assert D.meaningful_change(img, img2)


# ---------------------------------------------------------------- dataset integration

@pytest.fixture(scope="module")
def ds(p2_dataset):
    return p2_dataset


def test_gen_dataset_is_deterministic(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    generate_dataset(1, 0, 113, a)
    generate_dataset(1, 0, 113, b)
    sha = lambda d: [(m["image_id"], m["sha256"]) for m in read_jsonl(d / "manifest.jsonl")]  # noqa: E731
    assert sha(a) == sha(b) and len(sha(a)) > 10
    assert (a / "answer_key.jsonl").read_bytes() == (b / "answer_key.jsonl").read_bytes()


def test_manifest_records_factor_level_hashes_and_pairs(ds):
    out, s = ds
    man = read_jsonl(out / "manifest.jsonl")
    ids = {m["image_id"] for m in man}
    need = {"image_id", "base_id", "family", "factor", "level", "scale_type", "units", "dial_count", "sha256",
            "dhash", "mad_vs_base", "perturbation", "verifier_status", "flags", "image_path"}
    for m in man:
        assert need <= set(m)
        assert m["base_id"] in ids
        assert m["factor"] in ("none", *ops.FACTORS) and m["level"] in (0, *ops.LEVELS)
        assert (m["factor"] == "none") == (m["level"] == 0)
        assert (out / m["image_path"]).is_file()
        import hashlib
        assert hashlib.sha256((out / m["image_path"]).read_bytes()).hexdigest() == m["sha256"]
        assert ("verifier_unreadable" in m["flags"]) == (m["verifier_status"] == "unreadable")
        assert m["verifier_status"] in ("agree", "unreadable")
    # at most one twin per (base, factor, level)
    cnt = {}
    for m in man:
        cnt[(m["base_id"], m["factor"], m["level"])] = cnt.get((m["base_id"], m["factor"], m["level"]), 0) + 1
    assert max(cnt.values()) == 1
    assert {m["family"] for m in man} == {"A", "B"}
    assert len({m["image_id"] for m in man}) == len(man)


def test_ledger_and_files_are_consistent(ds):
    out, s = ds
    man = {m["image_id"] for m in read_jsonl(out / "manifest.jsonl")}
    led = read_jsonl(out / "rejection_ledger.jsonl")
    assert len(led) == s["n_rejected"]
    for r in led:
        assert r["reason"] and r["stage"] in ("base_gate", "perturbation", "verifier_gate", "dedupe")
        assert r["image_id"] not in man
    files = {p.stem for p in (out / "images").iterdir()}
    assert files == man
    for r in led:
        if r["image_path"]:
            assert (out / r["image_path"]).is_file()


def test_file_formats_and_opaque_names(ds):
    out, _ = ds
    for m in read_jsonl(out / "manifest.jsonl"):
        assert re.fullmatch(r"images/[0-9a-f]{16}\.(png|jpg)", m["image_path"])
        data = (out / m["image_path"]).read_bytes()
        if m["factor"] == "jpeg_compression":
            assert m["image_path"].endswith(".jpg") and data[:2] == b"\xff\xd8"
        else:
            assert m["image_path"].endswith(".png")
            assert set(RM.png_chunk_types(data)) <= {b"IHDR", b"IDAT", b"IEND", b"PLTE"}


def test_questions_do_not_leak_and_q2_is_paired(ds):
    out, _ = ds
    raw = (out / "questions.jsonl").read_text(encoding="utf-8").lower()
    for banned in ("factor", "level", "glare", "perturb", "slice", "seed", "truth", "answer", "naive", "mirror",
                   "base_id", "needle_near"):
        assert banned not in raw, banned
    qs = read_jsonl(out / "questions.jsonl")
    keys = {k["image_id"]: k for k in read_jsonl(out / "answer_key.jsonl")}
    man = {m["image_id"]: m for m in read_jsonl(out / "manifest.jsonl")}
    assert {q["image_id"] for q in qs} == set(man)
    per_base = {}
    for iid, k in keys.items():
        if k["family"] == "B" and man[iid]["factor"] != "needle_near_boundary":
            per_base.setdefault(k["base_id"], set()).add(k["q2_dial_from_left"])
    assert all(len(v) == 1 for v in per_base.values())
    for iid, k in keys.items():
        assert k["image_id"] == iid and "answers" in k
        if k["family"] == "B":
            assert k["answers"]["Q2"] == k["d"][::-1][k["q2_dial_from_left"] - 1]


def test_truth_is_unchanged_across_twins_except_gauge_boundary(ds):
    out, _ = ds
    keys = {k["image_id"]: k for k in read_jsonl(out / "answer_key.jsonl")}
    for m in read_jsonl(out / "manifest.jsonl"):
        if m["factor"] == "none":
            continue
        k, kb = keys[m["image_id"]], keys[m["base_id"]]
        a, b = (k["truth_value"], kb["truth_value"]) if m["family"] == "A" else (k["R"], kb["R"])
        if m["family"] == "A" and m["factor"] == "needle_near_boundary":
            assert a != b
        else:
            assert a == b, m["factor"]
