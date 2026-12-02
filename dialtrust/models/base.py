"""Adapter interface, request/response records and the tolerant JSON parser.

Every model, local or remote, is asked the same question and must answer with
{"reading": <number>, "units": "<string>", "confidence": <0..1>}. Raw text always goes through
parse_response, so baselines exercise the same parsing path as API models.
"""
from __future__ import annotations

import json
import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class Request:
    question_id: str
    qtype: str                       # "Q1" | "Q2"
    prompt: str
    image_paths: list                # absolute paths; one image today, two for the Q3 billing pairs
    context: dict | None = None      # private answer-key row. Given to local baselines only, never to API models


@dataclass
class RawResponse:
    text: str
    model_id: str
    from_cache: bool = False
    latency_s: float = 0.0
    usage: dict = field(default_factory=dict)


class ModelAdapter(ABC):
    model_id: str = ""
    kind: str = "baseline"           # "baseline" | "api"

    @abstractmethod
    def predict(self, req: Request) -> RawResponse: ...


@dataclass
class Parsed:
    reading: float | None
    units: str | None
    confidence: float | None
    valid: bool
    error: str = ""
    flags: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"reading": self.reading, "units": self.units, "confidence": self.confidence,
                "valid": self.valid, "error": self.error, "flags": self.flags}


_NUM_PREFIX = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?")


def _to_float(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(v) else None
    if isinstance(v, str):
        m = _NUM_PREFIX.match(v.strip().replace(",", ""))
        if m:
            return float(m.group(0))
    return None


def _extract_object(text: str):
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE)
    try:
        v = json.loads(s)
        if isinstance(v, dict):
            return v
    except ValueError:
        pass
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", s):
        try:
            v, _ = dec.raw_decode(s[m.start():])
        except ValueError:
            continue
        if isinstance(v, dict):
            return v
    return None


def parse_response(text: str) -> Parsed:
    """Tolerant parse. `valid` means a finite numeric `reading` was found."""
    obj = _extract_object(text or "")
    if obj is None:
        return Parsed(None, None, None, False, "no_json_object")
    low = {str(k).lower(): v for k, v in obj.items()}
    flags = []
    reading = _to_float(low.get("reading"))
    units = low.get("units")
    units = str(units).strip() if units is not None else None
    conf = _to_float(low.get("confidence"))
    if conf is not None:
        if 1.0 < conf <= 100.0:
            conf, flags = conf / 100.0, flags + ["confidence_percent"]
        elif conf < 0.0 or conf > 100.0:
            conf, flags = min(1.0, max(0.0, conf)), flags + ["confidence_clipped"]
    if "confidence" not in low:
        flags.append("confidence_missing")
    if reading is None:
        return Parsed(None, units, conf, False, "reading_not_numeric", flags)
    return Parsed(reading, units, conf, True, "", flags)
