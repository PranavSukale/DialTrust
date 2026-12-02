"""Orchestrator: self-test gate -> pre-flight -> run models -> results files.

Exit codes used by the CLI: 0 ok, 2 self-test failed, 3 missing API key, 4 replay miss, 5 request cap.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .harness import Item, answer_items, load_items, summarize
from .models.api import KEY_ENV, ApiModel, MissingApiKey, ReplayMiss
from .models.baselines import ClassicalCVModel, OracleModel, RandomModel
from .models.cache import ResponseCache
from .selftest import SelfTestFailure, assert_self_test, run_self_test

BASELINES = ("oracle", "random", "classical_cv")


class RequestCapExceeded(RuntimeError):
    pass


def build_api_model(spec: str, cache: ResponseCache, replay: bool, **kw) -> ApiModel:
    if ":" not in spec:
        raise ValueError(f"model spec {spec!r} must look like provider:model, e.g. openai:<model-name>")
    provider, model = spec.split(":", 1)
    return ApiModel(provider, model, cache, replay=replay, **kw)


def evaluate(dataset: Path, api_models: list[str], out_dir: Path, cache_dir: Path = Path("cache"),
             replay: bool = False, max_requests: int = 600, limit: int | None = None, params: dict | None = None,
             min_items: int = 50, min_clean: int = 10, transport=None, env=None, sleep=None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = load_items(dataset)

    # 1. gate: nothing below runs, and no key is read, unless this passes
    checks = run_self_test(items, min_items=min_items, min_clean=min_clean)
    (out_dir / "selftest.json").write_text(json.dumps([c.to_dict() for c in checks], indent=2), encoding="utf-8")
    assert_self_test(checks)

    graded = items[:limit] if limit else items

    # 2. pre-flight for API models
    cache = ResponseCache(cache_dir)
    adapters, total_pending = [], 0
    env_map = os.environ if env is None else env
    for spec in api_models:
        kw = {k: v for k, v in (("transport", transport), ("env", env), ("params", params), ("sleep", sleep)) if v is not None}
        ad = build_api_model(spec, cache, replay, **kw)
        pending = [it for it in graded if not ad.is_cached(it.request(False))]
        if pending and replay:
            raise ReplayMiss(f"replay mode: {len(pending)} of {len(graded)} requests for {ad.model_id} are not in "
                             f"{cache_dir} (first: {pending[0].qid})")
        if pending and not env_map.get(KEY_ENV[ad.provider]):
            raise MissingApiKey(f"environment variable {KEY_ENV[ad.provider]} is not set "
                                f"({len(pending)} uncached requests for {ad.model_id})")
        total_pending += len(pending)
        adapters.append(ad)
    if total_pending > max_requests:
        raise RequestCapExceeded(f"{total_pending} uncached API requests exceed --max-requests {max_requests}")

    # 3. run
    all_rows, summary = [], {"dataset": str(dataset), "n_questions": len(graded), "replay": replay, "models": {}}
    for ad in [OracleModel(), RandomModel(), ClassicalCVModel(), *adapters]:
        rows = answer_items(ad, graded)
        all_rows += rows
        summary["models"][ad.model_id] = {
            "kind": ad.kind, "uncached_requests": getattr(ad, "requests_made", 0),
            "served_from_cache": sum(r["from_cache"] for r in rows) if ad.kind == "api" else None,
            **summarize(rows)}
    with open(out_dir / "results.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary
