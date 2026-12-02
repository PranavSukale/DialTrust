"""Request/response cache. One JSON file per request, keyed by a hash of everything that determines the answer.

The key covers provider, model, prompt, image bytes (by SHA-256), sampling parameters and the adapter
version. It never covers an API key, and no header or key is ever written. Replay mode reads these
files and nothing else.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

ADAPTER_VERSION = "1"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def request_key(provider: str, model: str, prompt: str, image_sha256s: list, params: dict) -> str:
    blob = json.dumps({"v": ADAPTER_VERSION, "provider": provider, "model": model,
                       "prompt_sha256": sha256_bytes(prompt.encode("utf-8")),
                       "images": list(image_sha256s), "params": params}, sort_keys=True)
    return sha256_bytes(blob.encode("utf-8"))


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


class ResponseCache:
    def __init__(self, root):
        self.root = Path(root)

    def _path(self, provider: str, model: str, key: str) -> Path:
        return self.root / f"{_safe(provider)}__{_safe(model)}" / f"{key}.json"

    def get(self, provider: str, model: str, key: str) -> dict | None:
        p = self._path(provider, model, key)
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

    def has(self, provider: str, model: str, key: str) -> bool:
        return self._path(provider, model, key).is_file()

    def put(self, provider: str, model: str, key: str, record: dict) -> None:
        p = self._path(provider, model, key)
        p.parent.mkdir(parents=True, exist_ok=True)
        rec = dict(record, key=key, provider=provider, model=model, adapter_version=ADAPTER_VERSION,
                   recorded_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1, sort_keys=True), encoding="utf-8")
        tmp.replace(p)
