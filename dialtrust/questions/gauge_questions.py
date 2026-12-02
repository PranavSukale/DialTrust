"""Questions shown to models for Family A. No scale type, units or value appear in the prompt."""
from __future__ import annotations

from .meter_questions import RESPONSE_FORMAT

_JSON = (
    'Respond with JSON only, in exactly this form: '
    '{"reading": <number>, "units": "<units printed on the dial>", "confidence": <number between 0 and 1>}.'
)


def q1_prompt() -> str:
    return (
        "This image shows an analog gauge with a needle over a dial face. Read the value indicated by the "
        "needle on the main scale: the black scale, in the unit printed in black in the lower half of the dial. "
        "If the gauge has a second scale in a different colour, ignore it. "
        "If the scale is logarithmic, the labelled marks are powers of ten and the unlabelled marks between "
        "two labels are 2x to 9x the lower label. "
        "Q1: What value does the needle indicate? " + _JSON)


def build_questions(image_id: str, image_path: str) -> list[dict]:
    return [{"question_id": f"{image_id}-Q1", "image_id": image_id, "image_path": image_path, "type": "Q1",
             "prompt": q1_prompt(), "response_format": RESPONSE_FORMAT}]
