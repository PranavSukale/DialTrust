"""Evaluation harness core: load questions, run an adapter, score, summarise."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .meter_pipeline import read_jsonl
from .models.base import ModelAdapter, Request, parse_response
from .scoring.basic import family_of, score_item
from .scoring.stats import wilson_ci


@dataclass
class Item:
    question: dict
    key: dict
    manifest: dict | None
    image_paths: list

    @property
    def qid(self): return self.question["question_id"]
    @property
    def qtype(self): return self.question["type"]
    @property
    def family(self): return family_of(self.key)
    @property
    def factor(self): return self.manifest["factor"] if self.manifest else None
    @property
    def level(self): return self.manifest["level"] if self.manifest else None

    def request(self, with_context: bool) -> Request:
        return Request(self.qid, self.qtype, self.question["prompt"], self.image_paths,
                       self.key if with_context else None)


def load_items(dataset: Path) -> list[Item]:
    ds = Path(dataset)
    keys = {k["image_id"]: k for k in read_jsonl(ds / "answer_key.jsonl")}
    man_path = ds / "manifest.jsonl"
    man = {m["image_id"]: m for m in read_jsonl(man_path)} if man_path.exists() else {}
    items = []
    for q in read_jsonl(ds / "questions.jsonl"):
        items.append(Item(q, keys[q["image_id"]], man.get(q["image_id"]), [str(ds / q["image_path"])]))
    return items


def answer_items(adapter: ModelAdapter, items: list[Item]) -> list[dict]:
    """Ask every question, parse, score. Baselines get the private key row; API models never do."""
    rows = []
    for it in items:
        raw = adapter.predict(it.request(with_context=adapter.kind == "baseline"))
        parsed = parse_response(raw.text)
        rows.append({
            "model_id": adapter.model_id, "question_id": it.qid, "type": it.qtype, "family": it.family,
            "factor": it.factor, "level": it.level, "raw_text": raw.text, "from_cache": raw.from_cache,
            "latency_s": round(raw.latency_s, 3), "parsed": parsed.to_dict(), "score": score_item(it.key, it.qtype, parsed),
        })
    return rows


def _rate(rows) -> dict:
    n = len(rows)
    k = sum(r["score"]["correct"] for r in rows)
    lo, hi = wilson_ci(k, n)
    return {"n": n, "correct": k, "accuracy": (k / n) if n else None, "ci95": [lo, hi]}


def summarize(rows: list[dict]) -> dict:
    out = {"overall": _rate(rows),
           "valid_json_rate": (sum(r["parsed"]["valid"] for r in rows) / len(rows)) if rows else None,
           "abstain_rate": (sum(r["parsed"]["reading"] is None for r in rows) / len(rows)) if rows else None}
    for name, keyf in (("by_family", lambda r: r["family"]), ("by_type", lambda r: r["type"]),
                       ("by_family_type", lambda r: f"{r['family']}-{r['type']}")):
        g = defaultdict(list)
        for r in rows:
            g[keyf(r)].append(r)
        out[name] = {k: _rate(v) for k, v in sorted(g.items())}
    cells = defaultdict(list)
    for r in rows:
        if r["factor"] is not None:
            cells[f"{r['factor']}|{r['level']}"].append(r)
    out["by_factor_level"] = {k: _rate(v) for k, v in sorted(cells.items())}
    return out
