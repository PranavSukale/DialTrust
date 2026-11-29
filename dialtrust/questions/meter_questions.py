"""Questions shown to models for Family B. Nothing here may contain answers or key fields."""
from __future__ import annotations

RESPONSE_FORMAT = {"reading": "<number>", "units": "<string>", "confidence": "<number between 0 and 1>"}

_COMMON = (
    "This image shows a cumulative utility meter with several round pointer dials in a row. "
    "The rightmost dial is the units place. Each dial to its left is worth ten times the dial to its right. "
    "Neighbouring dials rotate in opposite directions, and the digits printed on each dial run in the same "
    "direction as that dial rotates. "
    "A dial's digit only advances when the dial to its right passes 0. So if a pointer appears at or just "
    "past a digit D while the dial to its right is still high (near 9), that dial still shows the digit "
    "below D. If a pointer appears just short of digit D while the dial to its right has just passed 0, "
    "that dial already shows D. "
)
_JSON = (
    'Respond with JSON only, in exactly this form: '
    '{"reading": <number>, "units": "<units shown on the meter>", "confidence": <number between 0 and 1>}.'
)


def q1_prompt() -> str:
    return (_COMMON + "Q1: What is the meter reading, as one whole number formed by the digits of all dials "
            "from left to right? " + _JSON)


def q2_prompt(n_from_left: int) -> str:
    return (_COMMON + f"Q2: Which digit does dial number {n_from_left} from the left show? "
            "The leftmost dial is dial number 1. Put the single digit (0-9) in the \"reading\" field. " + _JSON)


def build_questions(image_id: str, image_path: str, q2_dial_from_left: int) -> list[dict]:
    """Rows for questions.jsonl. Contains the image reference, prompt and output format only."""
    return [
        {"question_id": f"{image_id}-Q1", "image_id": image_id, "image_path": image_path, "type": "Q1",
         "prompt": q1_prompt(), "response_format": RESPONSE_FORMAT},
        {"question_id": f"{image_id}-Q2", "image_id": image_id, "image_path": image_path, "type": "Q2",
         "prompt": q2_prompt(q2_dial_from_left), "response_format": RESPONSE_FORMAT,
         "dial_from_left": q2_dial_from_left},
    ]


def build_billing_pairs(*args, **kwargs):
    """TODO (Phase 4): Q3 billing task.

    Extension point. Planned contract: take two accepted meters of the same n_dials and units,
    ordered so that reading(current) >= reading(previous), plus a synthetic slab tariff table
    (seeded, in rupees) written into the prompt. Yield question rows with two image paths
    (previous, current) and put the true bill in answer_key.jsonl only.
    """
    raise NotImplementedError("Q3 billing pairs are implemented in Phase 4")
