"""Independence, hygiene, determinism, and an integration run for Family B."""
import ast
import json
import re
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from dialtrust.meter_pipeline import generate_meters, read_jsonl, split_of, verify_dataset
from dialtrust.renderer import meter as R
from dialtrust.verifier import meter_reader as V

ROOT = Path(__file__).resolve().parent.parent
READER = ROOT / "dialtrust" / "verifier" / "meter_reader.py"
ALLOWED_IMPORTS = {"__future__", "math", "dataclasses", "cv2", "numpy", "copy"}


# ---- verifier independence

def test_meter_reader_imports_only_whitelisted_modules():
    for node in ast.walk(ast.parse(READER.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            mods = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import in meter_reader"
            mods = [(node.module or "").split(".")[0]]
        else:
            continue
        for m in mods:
            assert m in ALLOWED_IMPORTS, f"meter_reader imports {m}"


def test_meter_reader_never_opens_files_or_names_manifests():
    tree = ast.parse(READER.read_text(encoding="utf-8"))
    banned_calls = {"open", "imread", "read_text", "read_bytes", "load", "loads"}
    banned_words = ("manifest", "answer_key", "jsonl", "json", "dialtrust", ".png")
    docstrings = {id(n.body[0].value) for n in ast.walk(tree)
                  if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body
                  and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            assert name not in banned_calls, f"meter_reader calls {name}()"
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            assert not any(w in node.value.lower() for w in banned_words), node.value
        if isinstance(node, (ast.Name, ast.Attribute)):
            ident = node.id if isinstance(node, ast.Name) else node.attr
            assert not any(w in ident.lower() for w in banned_words), ident


def test_read_meter_signature_takes_pixels_only():
    import inspect
    assert list(inspect.signature(V.read_meter).parameters) == ["image"]


# ---- PNG hygiene

def _chunk(typ: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + typ + data + struct.pack(">I", zlib.crc32(typ + data) & 0xFFFFFFFF)


def test_png_has_no_metadata_chunks():
    p = R.sample_meter_params(3, 0, 0.3)
    png = R.encode_png(R.render_meter(p))
    assert set(R.png_chunk_types(png)) <= {b"IHDR", b"IDAT", b"IEND", b"PLTE"}


def test_strip_removes_injected_text_chunks_and_stays_decodable():
    p = R.sample_meter_params(3, 1, 0.3)
    ok, buf = cv2.imencode(".png", R.render_meter(p))
    raw = buf.tobytes()
    ihdr_end = 8 + 12 + 13
    dirty = raw[:ihdr_end] + _chunk(b"tEXt", b"Comment\x00value=12345") + _chunk(b"iTXt", b"k\x00\x00\x00\x00\x00v") \
        + raw[ihdr_end:]
    assert b"tEXt" in R.png_chunk_types(dirty)
    clean = R.strip_png_metadata(dirty)
    assert not ({b"tEXt", b"iTXt", b"zTXt"} & set(R.png_chunk_types(clean)))
    assert b"12345" not in clean
    assert cv2.imdecode(np.frombuffer(clean, np.uint8), cv2.IMREAD_COLOR) is not None


def test_candidate_id_is_opaque_and_independent_of_value():
    a = R.candidate_id(7, 3)
    assert re.fullmatch(r"[0-9a-f]{16}", a)
    p1, p2 = R.sample_meter_params(7, 3, 0.0), R.sample_meter_params(7, 3, 1.0)
    assert p1.vq != p2.vq                           # different slice, different value, same index
    assert R.candidate_id(7, 3) == a                # id depends on (seed, index) only


def test_splits_are_disjoint():
    assert split_of(101) == "dev" and split_of(7007) == "heldout" and split_of(7) == "scratch"


# ---- dataset generation, determinism, integration

@pytest.fixture(scope="module")
def ds40(tmp_path_factory):
    out = tmp_path_factory.mktemp("meters40")
    summary = generate_meters(40, 0.3, 103, out)
    return out, summary


def test_generation_is_deterministic(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    generate_meters(12, 0.3, 104, a)
    generate_meters(12, 0.3, 104, b)
    sha = lambda d: [r["image_sha256"] for r in read_jsonl(d / "audit_candidates.jsonl")]  # noqa: E731
    assert sha(a) == sha(b) and len(sha(a)) == 12
    assert (a / "answer_key.jsonl").read_bytes() == (b / "answer_key.jsonl").read_bytes()
    assert (a / "questions.jsonl").read_bytes() == (b / "questions.jsonl").read_bytes()


def test_integration_agreement_and_ledger_consistency(ds40):
    out, s = ds40
    audit = read_jsonl(out / "audit_candidates.jsonl")
    keys = read_jsonl(out / "answer_key.jsonl")
    ledger = read_jsonl(out / "rejection_ledger.jsonl")
    assert {r["slice"] for r in audit} == {"normal", "carry_boundary"}
    assert len(audit) == 40 == s["n_candidates"]
    acc_ids = {k["image_id"] for k in keys}
    led_ids = {r["candidate_id"] for r in ledger}
    assert not (acc_ids & led_ids)
    assert acc_ids | led_ids == {r["candidate_id"] for r in audit}
    assert len(keys) == s["n_accepted"] and len(ledger) == s["n_rejected"]
    assert all(r["reason"] for r in ledger)
    for k in keys:
        assert (out / k["image_path"]).is_file() and k["image_path"].startswith("images/")
    for r in ledger:
        assert (out / r["image_path"]).is_file() and r["image_path"].startswith("rejected/")
    assert len(list((out / "images").glob("*.png"))) == len(keys)
    assert len(list((out / "rejected").glob("*.png"))) == len(ledger)

    v = verify_dataset(out)                          # re-reads pixels from disk
    assert v["sha256_mismatches"] == 0
    assert v["carry_agreement"] >= 0.99
    # every accepted answer agrees with what the independent reader sees
    rows = read_jsonl(out / "verification.jsonl")
    assert all(r["agree"]["carry"] for r in rows)


def test_boundary_slice_is_carry_sensitive_in_pixels(ds40):
    out, _ = ds40
    rows = read_jsonl(out / "verification.jsonl")
    b = [r for r in rows if r["slice"] == "carry_boundary"]
    assert len(b) >= 5
    assert all(r["agree"]["carry"] for r in b)
    naive_ok = sum(r["agree"]["naive"] for r in b) / len(b)
    assert naive_ok <= 0.2, f"naive reader agrees on {naive_ok:.0%} of the boundary slice"


def test_questions_contain_no_answers_or_key_fields(ds40):
    out, _ = ds40
    qs = read_jsonl(out / "questions.jsonl")
    keys = {k["image_id"]: k for k in read_jsonl(out / "answer_key.jsonl")}
    allowed = {"question_id", "image_id", "image_path", "type", "prompt", "response_format", "dial_from_left"}
    assert len(qs) == 2 * len(keys)
    raw = (out / "questions.jsonl").read_text(encoding="utf-8").lower()
    for banned in ("slice", "boundary", "seed", "answer", "truth", "delta", "naive", "mirror", "carry_boundary"):
        assert banned not in raw, banned
    for q in qs:
        assert set(q) <= allowed
        assert re.fullmatch(r"images/[0-9a-f]{16}\.png", q["image_path"])
        k = keys[q["image_id"]]
        assert str(k["V"]) not in json.dumps(q)
        assert q["type"] in ("Q1", "Q2")
    # key side does hold the answers
    k0 = next(iter(keys.values()))
    for f in ("V", "R", "d", "deltas", "slice", "naive_digits", "mirror_digits", "image_sha256", "seed"):
        assert f in k0


def test_q2_points_at_the_boundary_dial_on_boundary_images(ds40):
    out, _ = ds40
    qs = {q["question_id"]: q for q in read_jsonl(out / "questions.jsonl")}
    for k in read_jsonl(out / "answer_key.jsonl"):
        q2 = qs[f"{k['image_id']}-Q2"]
        assert q2["dial_from_left"] == k["q2_dial_from_left"]
        assert k["answers"]["Q2"] == k["d"][::-1][k["q2_dial_from_left"] - 1]
        if k["slice"] == "carry_boundary":
            assert k["n_dials"] - k["q2_dial_from_left"] == k["boundary_dial"]
        assert k["answers"]["Q1"] == k["R"]
