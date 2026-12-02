"""Local baselines: oracle, random, classical CV, and an anti-oracle used only as a negative control.

Baselines receive the private key row as `req.context`, but each one reads only what it is allowed to:
- oracle: the answer (that is its definition).
- random: the answer space (scale range, dial count, unit list). Never the answer.
- classical CV: pixels plus the printed scale spec and units, because it cannot read text. Never the answer.
tests/test_models.py mutates the answer fields and checks that random and classical CV do not change.
"""
from __future__ import annotations

import hashlib
import json

import cv2
import numpy as np

from ..renderer.meter import UNITS as METER_UNITS
from ..renderer.params import DUAL_PRESETS, LINEAR_PRESETS, LOG_PRESETS
from ..scoring.basic import family_of, from_fraction, gauge_spec, truth_of
from ..verifier.gauge_reader import read_gauge
from ..verifier.meter_reader import read_meter
from .base import ModelAdapter, RawResponse, Request

RANDOM_SEED = 12345
UNIT_POOL = sorted({p[0] for p in LINEAR_PRESETS} | {p[0] for p in LOG_PRESETS} | {p[0] for p in DUAL_PRESETS}
                   | set(METER_UNITS))


def public_view(key: dict, qtype: str) -> dict:
    """The only fields the random and classical baselines may read."""
    if family_of(key) == "A":
        return {"family": "A", "spec": gauge_spec(key), "units": key["units"]}
    return {"family": "B", "n_dials": int(key["n_dials"]), "units": key["units"], "qtype": qtype,
            "dial_from_left": int(key["q2_dial_from_left"]) if qtype == "Q2" else None}


def _json(reading, units, conf) -> str:
    return json.dumps({"reading": reading, "units": units, "confidence": conf})


class OracleModel(ModelAdapter):
    model_id, kind = "oracle", "baseline"

    def predict(self, req: Request) -> RawResponse:
        k = req.context
        return RawResponse(_json(truth_of(k, req.qtype), k["units"], 1.0), self.model_id)


class AntiOracleModel(ModelAdapter):
    """Always wrong by construction. A scorer that gives it credit is broken."""
    model_id, kind = "anti_oracle", "baseline"

    def predict(self, req: Request) -> RawResponse:
        k, t = req.context, truth_of(req.context, req.qtype)
        if family_of(k) == "A":
            spec = gauge_spec(k)
            from ..scoring.basic import to_fraction
            f = to_fraction(t, spec)
            wrong = from_fraction(f + 0.25 if f < 0.5 else f - 0.25, spec)
        elif req.qtype == "Q2":
            wrong = (int(t) + 1) % 10
        else:
            wrong = int(t) + 1
        return RawResponse(_json(wrong, k["units"], 1.0), self.model_id)


class RandomModel(ModelAdapter):
    model_id, kind = "random", "baseline"

    def predict(self, req: Request) -> RawResponse:
        v = public_view(req.context, req.qtype)
        h = int(hashlib.sha256(req.question_id.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(np.random.SeedSequence([RANDOM_SEED, h]))
        units = UNIT_POOL[int(rng.integers(len(UNIT_POOL)))]
        if v["family"] == "A":
            reading = round(from_fraction(float(rng.uniform(0, 1)), v["spec"]), 6)
        elif req.qtype == "Q2":
            reading = int(rng.integers(0, 10))
        else:
            reading = int(rng.integers(0, 10 ** v["n_dials"]))
        return RawResponse(_json(reading, units, round(float(rng.uniform(0, 1)), 3)), self.model_id)


class ClassicalCVModel(ModelAdapter):
    """The Phase 0/1 verifiers run as a model. Abstains (reading null) when the reader refuses."""
    model_id, kind = "classical_cv", "baseline"

    def predict(self, req: Request) -> RawResponse:
        v = public_view(req.context, req.qtype)
        img = cv2.imread(str(req.image_paths[0]), cv2.IMREAD_COLOR)
        reading = None
        if v["family"] == "A":
            rd = read_gauge(img, v["spec"])
            if rd.ok:
                reading = round(rd.value, 6)
        else:
            rd = read_meter(img)
            if rd.ok and rd.digits:
                if req.qtype == "Q2":
                    k = rd.n_dials - v["dial_from_left"]
                    reading = rd.digits[k] if 0 <= k < len(rd.digits) else None
                else:
                    reading = rd.value
        conf = 1.0 if reading is not None else 0.0
        return RawResponse(_json(reading, v["units"], conf), self.model_id)
