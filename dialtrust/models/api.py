"""API model adapters: OpenAI, Anthropic, Gemini. Plain HTTPS through an injectable transport.

Status: written from the providers' public REST documentation and exercised in tests only against a
fake transport. They have not been run against the live services (no keys were available when this
was written). Keys are read from environment variables only, are sent in request headers, and are
never stored, cached or included in error messages.
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from .base import ModelAdapter, RawResponse, Request
from .cache import ResponseCache, request_key, sha256_bytes

KEY_ENV = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY"}
DEFAULT_PARAMS = {"temperature": 0, "max_tokens": 300}
RETRY_STATUS = {429, 500, 502, 503, 504}
BACKOFF = (1.0, 2.0, 4.0)


class MissingApiKey(RuntimeError):
    pass


class ReplayMiss(RuntimeError):
    pass


class ApiError(RuntimeError):
    pass


def urllib_transport(url: str, headers: dict, body: bytes, timeout: float):
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except urllib.error.URLError as e:
        raise ApiError(f"network error: {type(e.reason).__name__}") from None


def _media_type(path: str) -> str:
    return "image/jpeg" if Path(path).suffix.lower() in (".jpg", ".jpeg") else "image/png"


class ApiModel(ModelAdapter):
    kind = "api"

    def __init__(self, provider: str, model: str, cache: ResponseCache, replay: bool = False, transport=None,
                 env=None, params: dict | None = None, sleep=time.sleep, timeout: float = 90.0):
        if provider not in KEY_ENV:
            raise ValueError(f"unknown provider {provider!r}; choose from {sorted(KEY_ENV)}")
        self.provider, self.model, self.cache, self.replay = provider, model, cache, replay
        self.transport = transport or urllib_transport
        self.env = os.environ if env is None else env
        self.params = dict(DEFAULT_PARAMS if params is None else params)
        self.sleep, self.timeout = sleep, timeout
        self.model_id = f"{provider}:{model}"
        self.requests_made = 0

    # ---- cache key
    def _images(self, req: Request):
        data = [Path(p).read_bytes() for p in req.image_paths]
        return data, [sha256_bytes(d) for d in data]

    def key_for(self, req: Request) -> str:
        _, shas = self._images(req)
        return request_key(self.provider, self.model, req.prompt, shas, self.params)

    def is_cached(self, req: Request) -> bool:
        return self.cache.has(self.provider, self.model, self.key_for(req))

    # ---- request bodies
    def _openai(self, prompt, images, paths):
        content = [{"type": "text", "text": prompt}] + [
            {"type": "image_url", "image_url": {"url": f"data:{_media_type(p)};base64,{base64.b64encode(d).decode()}"}}
            for d, p in zip(images, paths)]
        base = self.env.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        body = {"model": self.model, "messages": [{"role": "user", "content": content}], **self.params}
        return f"{base}/chat/completions", {"Content-Type": "application/json"}, body

    def _anthropic(self, prompt, images, paths):
        content = [{"type": "image", "source": {"type": "base64", "media_type": _media_type(p),
                                                "data": base64.b64encode(d).decode()}}
                   for d, p in zip(images, paths)] + [{"type": "text", "text": prompt}]
        body = {"model": self.model, "messages": [{"role": "user", "content": content}], **self.params}
        return ("https://api.anthropic.com/v1/messages",
                {"Content-Type": "application/json", "anthropic-version": "2023-06-01"}, body)

    def _gemini(self, prompt, images, paths):
        parts = [{"text": prompt}] + [{"inline_data": {"mime_type": _media_type(p), "data": base64.b64encode(d).decode()}}
                                      for d, p in zip(images, paths)]
        p = dict(self.params)
        cfg = {"temperature": p.pop("temperature", 0), "maxOutputTokens": p.pop("max_tokens", 300)}
        body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": {**cfg, **p}}
        return (f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
                {"Content-Type": "application/json"}, body)

    def _auth(self, headers: dict, key: str) -> dict:
        h = dict(headers)
        if self.provider == "openai":
            h["Authorization"] = f"Bearer {key}"
        elif self.provider == "anthropic":
            h["x-api-key"] = key
        else:
            h["x-goog-api-key"] = key
        return h

    def _extract(self, payload: dict):
        if self.provider == "openai":
            return payload["choices"][0]["message"]["content"] or "", payload.get("usage", {})
        if self.provider == "anthropic":
            return "".join(b.get("text", "") for b in payload.get("content", []) if b.get("type") == "text"), \
                payload.get("usage", {})
        cands = payload.get("candidates") or []
        parts = cands[0].get("content", {}).get("parts", []) if cands else []
        return "".join(p.get("text", "") for p in parts), payload.get("usageMetadata", {})

    # ---- main entry
    def predict(self, req: Request) -> RawResponse:
        images, shas = self._images(req)
        key = request_key(self.provider, self.model, req.prompt, shas, self.params)
        hit = self.cache.get(self.provider, self.model, key)
        if hit is not None:
            return RawResponse(hit["response_text"], self.model_id, True, 0.0, hit.get("usage", {}))
        if self.replay:
            raise ReplayMiss(f"replay mode: no recorded response for {self.model_id} question {req.question_id} "
                             f"(key {key[:12]})")
        var = KEY_ENV[self.provider]
        api_key = self.env.get(var)
        if not api_key:
            raise MissingApiKey(f"environment variable {var} is not set (needed for {self.model_id})")
        build = {"openai": self._openai, "anthropic": self._anthropic, "gemini": self._gemini}[self.provider]
        url, headers, body = build(req.prompt, images, req.image_paths)
        headers = self._auth(headers, api_key)
        data = json.dumps(body).encode("utf-8")
        t0 = time.time()
        status, text = 0, ""
        for attempt in range(len(BACKOFF) + 1):
            status, text = self.transport(url, headers, data, self.timeout)
            self.requests_made += 1
            if status not in RETRY_STATUS or attempt == len(BACKOFF):
                break
            self.sleep(BACKOFF[attempt])
        if status != 200:
            raise ApiError(f"{self.model_id} returned HTTP {status}: {text[:200].replace(api_key, '***')}")
        try:
            out, usage = self._extract(json.loads(text))
        except (ValueError, KeyError, IndexError, TypeError):
            raise ApiError(f"{self.model_id} returned an unexpected payload shape") from None
        self.cache.put(self.provider, self.model, key, {
            "question_id": req.question_id, "prompt_sha256": sha256_bytes(req.prompt.encode("utf-8")),
            "image_sha256": shas, "params": self.params, "response_text": out, "usage": usage})
        return RawResponse(out, self.model_id, False, time.time() - t0, usage)
