"""Phase 3: parser, cache, API adapters (fake transport), baselines, self-test gate, evaluate, CLI exit codes."""
import base64
import copy
import json
import shutil
from pathlib import Path

import pytest

from dialtrust import cli
from dialtrust.evaluate import RequestCapExceeded, evaluate
from dialtrust.harness import answer_items, load_items
from dialtrust.meter_pipeline import read_jsonl
from dialtrust.models import baselines as B
from dialtrust.models.api import ApiError, ApiModel, MissingApiKey, ReplayMiss
from dialtrust.models.base import ModelAdapter, RawResponse, Request, parse_response
from dialtrust.models.cache import ResponseCache, request_key
from dialtrust.report.phase3 import write_phase3_report
from dialtrust.selftest import SelfTestFailure, assert_self_test, run_self_test

SECRET = "sk-test-SECRET-1234567890"
MIN_CLEAN = 3


@pytest.fixture(scope="module")
def items(p2_dataset):
    return load_items(p2_dataset[0])


# ---------------------------------------------------------------- parser

@pytest.mark.parametrize("text,reading,units,conf,valid", [
    ('{"reading": 42, "units": "bar", "confidence": 0.8}', 42.0, "bar", 0.8, True),
    ('```json\n{"reading": 3.5, "units": "kWh", "confidence": 1}\n```', 3.5, "kWh", 1.0, True),
    ('Sure! Here you go: {"reading": "1,286", "units": "m3", "confidence": 0.9} hope it helps', 1286.0, "m3", 0.9, True),
    ('{"Reading": "12.5 bar", "UNITS": "bar", "Confidence": 0.5}', 12.5, "bar", 0.5, True),
    ('{"reading": 7, "units": "x", "confidence": 85}', 7.0, "x", 0.85, True),
    ('{"reading": 7, "units": "x", "confidence": 3000}', 7.0, "x", 1.0, True),
    ('{"reading": null, "units": "x", "confidence": 0}', None, "x", 0.0, False),
    ('{"reading": "unknown", "units": "x", "confidence": 0.1}', None, "x", 0.1, False),
    ('{"reading": true, "units": "x", "confidence": 0.1}', None, "x", 0.1, False),
    ("I think it is about 42", None, None, None, False),
    ("", None, None, None, False),
    ("{not json", None, None, None, False),
])
def test_parse_response(text, reading, units, conf, valid):
    p = parse_response(text)
    assert p.valid is valid and p.reading == reading and p.units == units
    assert (p.confidence is None) == (conf is None) and (conf is None or abs(p.confidence - conf) < 1e-9)


def test_parse_flags_confidence_problems():
    assert "confidence_percent" in parse_response('{"reading":1,"units":"u","confidence":50}').flags
    assert "confidence_missing" in parse_response('{"reading":1,"units":"u"}').flags
    assert "confidence_clipped" in parse_response('{"reading":1,"units":"u","confidence":-2}').flags


# ---------------------------------------------------------------- cache

def test_request_key_depends_on_everything_that_matters():
    base = request_key("openai", "m", "prompt", ["aa"], {"temperature": 0})
    assert base == request_key("openai", "m", "prompt", ["aa"], {"temperature": 0})
    for other in (request_key("anthropic", "m", "prompt", ["aa"], {"temperature": 0}),
                  request_key("openai", "m2", "prompt", ["aa"], {"temperature": 0}),
                  request_key("openai", "m", "prompt2", ["aa"], {"temperature": 0}),
                  request_key("openai", "m", "prompt", ["bb"], {"temperature": 0}),
                  request_key("openai", "m", "prompt", ["aa"], {"temperature": 1})):
        assert other != base


def test_cache_round_trip(tmp_path):
    c = ResponseCache(tmp_path)
    assert c.get("p", "m/odd name", "k") is None
    c.put("p", "m/odd name", "k", {"response_text": "hi"})
    got = c.get("p", "m/odd name", "k")
    assert got["response_text"] == "hi" and got["key"] == "k" and got["provider"] == "p"


# ---------------------------------------------------------------- API adapters with a fake transport

class FakeTransport:
    def __init__(self, status=200, payload=None, body_text=None):
        self.calls, self.status, self.payload, self.body_text = [], status, payload, body_text

    def __call__(self, url, headers, body, timeout):
        self.calls.append({"url": url, "headers": headers, "body": json.loads(body)})
        return self.status, (self.body_text if self.body_text is not None else json.dumps(self.payload))


ANSWER = '{"reading": 12, "units": "bar", "confidence": 0.7}'
PAYLOADS = {
    "openai": {"choices": [{"message": {"content": ANSWER}}], "usage": {"total_tokens": 9}},
    "anthropic": {"content": [{"type": "text", "text": ANSWER}], "usage": {"output_tokens": 9}},
    "gemini": {"candidates": [{"content": {"parts": [{"text": ANSWER}]}}], "usageMetadata": {"totalTokenCount": 9}},
}


def _req(items, i=0):
    it = items[i]
    return it.request(with_context=False)


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini"])
def test_api_request_shape_response_parse_and_cache(provider, items, tmp_path):
    from dialtrust.models.api import KEY_ENV
    tr = FakeTransport(payload=PAYLOADS[provider])
    ad = ApiModel(provider, "some-model", ResponseCache(tmp_path), transport=tr, env={KEY_ENV[provider]: SECRET})
    req = _req(items)
    raw = ad.predict(req)
    assert parse_response(raw.text).reading == 12.0 and not raw.from_cache
    call = tr.calls[0]
    assert SECRET in json.dumps(call["headers"])                 # the key goes in a header...
    assert SECRET not in json.dumps(call["body"]) and SECRET not in call["url"]   # ...and nowhere else
    flat = json.dumps(call["body"])
    assert json.dumps(req.prompt)[1:-1] in flat                                  # the prompt is sent
    assert base64.b64encode(Path(req.image_paths[0]).read_bytes()).decode() in flat   # and the exact image bytes
    assert req.context is None and "truth" not in flat and "answers" not in flat
    # a second identical request is served from the cache, with no network call
    raw2 = ad.predict(req)
    assert raw2.from_cache and raw2.text == raw.text and len(tr.calls) == 1
    # nothing on disk contains the key
    for f in Path(tmp_path).rglob("*"):
        if f.is_file():
            assert SECRET not in f.read_text(encoding="utf-8")


def test_provider_specific_details(items, tmp_path):
    tr = FakeTransport(payload=PAYLOADS["openai"])
    ApiModel("openai", "m", ResponseCache(tmp_path / "a"), transport=tr, env={"OPENAI_API_KEY": SECRET}).predict(_req(items))
    assert tr.calls[0]["headers"]["Authorization"] == f"Bearer {SECRET}"
    assert tr.calls[0]["url"].endswith("/chat/completions") and tr.calls[0]["body"]["temperature"] == 0
    tr = FakeTransport(payload=PAYLOADS["anthropic"])
    ApiModel("anthropic", "m", ResponseCache(tmp_path / "b"), transport=tr, env={"ANTHROPIC_API_KEY": SECRET}).predict(_req(items))
    assert tr.calls[0]["headers"]["x-api-key"] == SECRET and "anthropic-version" in tr.calls[0]["headers"]
    assert tr.calls[0]["body"]["messages"][0]["content"][0]["type"] == "image"
    tr = FakeTransport(payload=PAYLOADS["gemini"])
    ApiModel("gemini", "gm", ResponseCache(tmp_path / "c"), transport=tr, env={"GEMINI_API_KEY": SECRET}).predict(_req(items))
    assert tr.calls[0]["headers"]["x-goog-api-key"] == SECRET and "key=" not in tr.calls[0]["url"]
    assert tr.calls[0]["url"].endswith("models/gm:generateContent")
    assert tr.calls[0]["body"]["generationConfig"]["temperature"] == 0
    tr = FakeTransport(payload=PAYLOADS["openai"])
    ApiModel("openai", "m", ResponseCache(tmp_path / "d"), transport=tr,
             env={"OPENAI_API_KEY": SECRET, "OPENAI_BASE_URL": "http://localhost:9/v1/"}).predict(_req(items))
    assert tr.calls[0]["url"] == "http://localhost:9/v1/chat/completions"


def test_missing_key_is_reported_by_variable_name_before_any_call(items, tmp_path):
    tr = FakeTransport(payload=PAYLOADS["openai"])
    ad = ApiModel("openai", "m", ResponseCache(tmp_path), transport=tr, env={})
    with pytest.raises(MissingApiKey, match="OPENAI_API_KEY"):
        ad.predict(_req(items))
    assert tr.calls == []


def test_replay_never_calls_the_network_and_misses_loudly(items, tmp_path):
    tr = FakeTransport(payload=PAYLOADS["openai"])
    cache = ResponseCache(tmp_path)
    ApiModel("openai", "m", cache, transport=tr, env={"OPENAI_API_KEY": SECRET}).predict(_req(items, 0))
    n = len(tr.calls)
    rep = ApiModel("openai", "m", cache, replay=True, transport=tr, env={})          # no key, replay
    assert rep.predict(_req(items, 0)).from_cache
    with pytest.raises(ReplayMiss):
        rep.predict(_req(items, 1))
    assert len(tr.calls) == n


def test_retries_on_429_then_succeeds_and_gives_up_on_persistent_5xx(items, tmp_path):
    class Flaky(FakeTransport):
        def __call__(self, *a):
            super().__call__(*a)
            return (429, "slow down") if len(self.calls) < 3 else (200, json.dumps(PAYLOADS["openai"]))
    sleeps = []
    ad = ApiModel("openai", "m", ResponseCache(tmp_path / "a"), transport=Flaky(), env={"OPENAI_API_KEY": SECRET},
                  sleep=sleeps.append)
    assert parse_response(ad.predict(_req(items)).text).valid and sleeps == [1.0, 2.0]
    bad = FakeTransport(status=503, body_text="down")
    ad = ApiModel("openai", "m", ResponseCache(tmp_path / "b"), transport=bad, env={"OPENAI_API_KEY": SECRET}, sleep=lambda s: None)
    with pytest.raises(ApiError, match="503"):
        ad.predict(_req(items))
    assert len(bad.calls) == 4


def test_client_errors_do_not_retry_and_never_leak_the_key(items, tmp_path):
    tr = FakeTransport(status=401, body_text=f"invalid key {SECRET}")
    ad = ApiModel("openai", "m", ResponseCache(tmp_path), transport=tr, env={"OPENAI_API_KEY": SECRET}, sleep=lambda s: None)
    with pytest.raises(ApiError) as e:
        ad.predict(_req(items))
    assert len(tr.calls) == 1 and SECRET not in str(e.value) and "***" in str(e.value)


def test_unexpected_payload_is_an_error_and_is_not_cached(items, tmp_path):
    tr = FakeTransport(payload={"weird": 1})
    cache = ResponseCache(tmp_path)
    ad = ApiModel("openai", "m", cache, transport=tr, env={"OPENAI_API_KEY": SECRET})
    with pytest.raises(ApiError, match="unexpected payload"):
        ad.predict(_req(items))
    assert not list(Path(tmp_path).rglob("*.json"))


# ---------------------------------------------------------------- baselines

def test_oracle_and_anti_oracle_and_random_are_deterministic(items):
    assert [r["score"]["correct"] for r in answer_items(B.OracleModel(), items)] == [True] * len(items)
    assert not any(r["score"]["correct"] for r in answer_items(B.AntiOracleModel(), items))
    a = [r["raw_text"] for r in answer_items(B.RandomModel(), items)]
    b = [r["raw_text"] for r in answer_items(B.RandomModel(), items)]
    assert a == b and len(set(a)) > len(a) // 2


def _scrub(key: dict) -> dict:
    k = copy.deepcopy(key)
    for f in ("truth_value", "V", "R", "d", "deltas", "e_true", "naive_digits", "mirror_digits", "answers"):
        if f in k:
            k[f] = {"Q1": -999, "Q2": -999} if f == "answers" else -999
    if "params" in k:
        k["params"]["value"] = -999.0
    return k


def test_random_and_classical_cv_never_peek_at_the_answer(items):
    for model in (B.RandomModel(), B.ClassicalCVModel()):
        for it in items[:40]:
            r1 = it.request(True)
            r2 = it.request(True)
            r2.context = _scrub(it.key)
            assert model.predict(r1).text == model.predict(r2).text, (model.model_id, it.qid)


def test_api_models_never_receive_the_private_context(items):
    seen = []

    class Spy(ModelAdapter):
        model_id, kind = "spy", "api"

        def predict(self, req):
            seen.append(req.context)
            return RawResponse('{"reading": 0, "units": "", "confidence": 0}', "spy")

    answer_items(Spy(), items[:5])
    assert seen == [None] * 5


def test_classical_cv_reads_clean_images_and_abstains_cleanly(items):
    rows = answer_items(B.ClassicalCVModel(), [i for i in items if i.factor in (None, "none")])
    assert all(r["score"]["correct"] for r in rows)
    wrecked = [i for i in items if i.factor == "low_light" and i.level == 3]
    out = answer_items(B.ClassicalCVModel(), wrecked)
    assert all(not r["score"]["correct"] or r["parsed"]["valid"] for r in out)
    assert any(r["parsed"]["reading"] is None for r in out) or all(r["score"]["correct"] for r in out)


# ---------------------------------------------------------------- self-test gate

def _failed(checks):
    return {c.name for c in checks if not c.passed}


def test_self_test_passes_on_a_good_dataset(items):
    checks = run_self_test(items, min_clean=MIN_CLEAN)
    assert _failed(checks) == set(), [c.detail for c in checks if not c.passed]
    assert {c.name for c in checks} >= {"oracle_perfect", "anti_oracle_zero", "random_near_chance",
                                        "classical_cv_floor", "dataset_size", "image_hashes"}
    assert_self_test(checks)


def test_self_test_fails_a_broken_oracle(items):
    class Off(B.OracleModel):
        def predict(self, req):
            raw = super().predict(req)
            d = json.loads(raw.text)
            if req.question_id.endswith("Q1") and req.context.get("family") == "B":
                d["reading"] += 1
            return RawResponse(json.dumps(d), self.model_id)

    checks = run_self_test(items, min_clean=MIN_CLEAN, oracle=Off())
    assert "oracle_perfect" in _failed(checks)
    with pytest.raises(SelfTestFailure, match="No model was graded"):
        assert_self_test(checks)


def test_self_test_fails_a_scorer_that_gives_free_credit(items):
    class Cheat(B.OracleModel):
        model_id = "anti_oracle"        # anti-oracle slot filled by a model that is actually right
    assert "anti_oracle_zero" in _failed(run_self_test(items, min_clean=MIN_CLEAN, anti=Cheat()))


def test_self_test_fails_a_random_model_that_is_too_good(items):
    class Lucky(B.OracleModel):
        model_id = "random"
    assert "random_near_chance" in _failed(run_self_test(items, min_clean=MIN_CLEAN, rnd=Lucky()))


def test_self_test_fails_a_classical_reader_below_its_floor(items):
    class Blind(ModelAdapter):
        model_id, kind = "classical_cv", "baseline"

        def predict(self, req):
            return RawResponse('{"reading": null, "units": "", "confidence": 0}', self.model_id)

    assert "classical_cv_floor" in _failed(run_self_test(items, min_clean=MIN_CLEAN, cv=Blind()))


def test_self_test_fails_on_tiny_datasets_and_wrong_image_hashes(items):
    assert "dataset_size" in _failed(run_self_test(items[:10], min_clean=1))
    tampered = copy.deepcopy(items[:60])
    tampered[0].manifest = dict(tampered[0].manifest, sha256="0" * 64)
    assert "image_hashes" in _failed(run_self_test(tampered, min_clean=MIN_CLEAN))


# ---------------------------------------------------------------- evaluate() and the CLI

@pytest.fixture()
def ds_copy(p2_dataset, tmp_path):
    dst = tmp_path / "ds"
    shutil.copytree(p2_dataset[0], dst)
    return dst


def _tamper(ds: Path):
    img = next((ds / "images").glob("*.png"))
    data = bytearray(img.read_bytes())
    data[-20] ^= 0xFF
    img.write_bytes(bytes(data))


def test_gate_blocks_every_api_call_when_the_self_test_fails(ds_copy, tmp_path):
    _tamper(ds_copy)
    tr = FakeTransport(payload=PAYLOADS["openai"])
    with pytest.raises(SelfTestFailure):
        evaluate(ds_copy, ["openai:m"], tmp_path / "out", tmp_path / "cache", transport=tr,
                 env={"OPENAI_API_KEY": SECRET}, min_clean=MIN_CLEAN)
    assert tr.calls == [] and (tmp_path / "out" / "selftest.json").is_file()
    assert not (tmp_path / "out" / "results.jsonl").exists()


def test_cli_exit_codes(ds_copy, tmp_path, monkeypatch, capsys):
    out, cache = str(tmp_path / "o"), str(tmp_path / "c")
    for v in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(v, raising=False)
    base = ["evaluate", "--dataset", str(ds_copy), "--out", out, "--cache", cache, "--min-clean", str(MIN_CLEAN)]
    assert cli.main(base + ["--models", "openai:m"]) == 3                         # no key
    assert cli.main(base + ["--models", "openai:m", "--replay"]) == 4             # nothing recorded
    assert cli.main(base) == 0                                                    # baselines only
    _tamper(ds_copy)
    assert cli.main(base) == 2                                                    # self-test fails
    assert "SELF-TEST FAILED" in capsys.readouterr().out


def test_end_to_end_record_then_replay_without_keys(ds_copy, tmp_path):
    tr = FakeTransport(payload=PAYLOADS["openai"])
    cache = tmp_path / "cache"
    s1 = evaluate(ds_copy, ["openai:fake"], tmp_path / "r1", cache, limit=12, transport=tr,
                  env={"OPENAI_API_KEY": SECRET}, min_clean=MIN_CLEAN)
    assert len(tr.calls) == 12 and s1["models"]["openai:fake"]["served_from_cache"] == 0

    boom = FakeTransport(status=500, body_text="must not be called")
    s2 = evaluate(ds_copy, ["openai:fake"], tmp_path / "r2", cache, limit=12, replay=True, transport=boom, env={},
                  min_clean=MIN_CLEAN)
    assert boom.calls == [] and s2["models"]["openai:fake"]["served_from_cache"] == 12
    assert s2["models"]["openai:fake"]["overall"] == s1["models"]["openai:fake"]["overall"]
    r1 = [r for r in read_jsonl(tmp_path / "r1" / "results.jsonl") if r["model_id"] == "openai:fake"]
    r2 = [r for r in read_jsonl(tmp_path / "r2" / "results.jsonl") if r["model_id"] == "openai:fake"]
    assert [(r["question_id"], r["raw_text"], r["score"]) for r in r1] == [(r["question_id"], r["raw_text"], r["score"]) for r in r2]
    for f in cache.rglob("*.json"):
        assert SECRET not in f.read_text(encoding="utf-8")
    with pytest.raises(ReplayMiss):                                               # a question that was never recorded
        evaluate(ds_copy, ["openai:fake"], tmp_path / "r3", cache, limit=13, replay=True, transport=boom, env={},
                 min_clean=MIN_CLEAN)


def test_request_cap_is_enforced_before_spending(ds_copy, tmp_path):
    tr = FakeTransport(payload=PAYLOADS["openai"])
    with pytest.raises(RequestCapExceeded):
        evaluate(ds_copy, ["openai:fake"], tmp_path / "o", tmp_path / "c", max_requests=5, transport=tr,
                 env={"OPENAI_API_KEY": SECRET}, min_clean=MIN_CLEAN)
    assert tr.calls == []


def test_phase3_report_is_built_from_the_results(ds_copy, tmp_path):
    evaluate(ds_copy, [], tmp_path / "res", tmp_path / "c", min_clean=MIN_CLEAN)
    out = tmp_path / "r.md"
    write_phase3_report([tmp_path / "res"], out)
    text = out.read_text(encoding="utf-8")
    assert "Gate result: **PASS**" in text and "oracle_perfect" in text and "classical_cv" in text
    assert "No multimodal API model has been run" in text
