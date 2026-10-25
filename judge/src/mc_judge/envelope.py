"""The ``v1/systemone`` request/response envelope (spec 9.1).

The planner's ``jev_client`` validates: the distribution covers exactly the
candidate labels, every probability is finite in 0..1 and sums to 1 +/- 0.001,
and the chosen label is an argmax.  This module produces answers that satisfy
that contract and rejects malformed requests with a clear error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

MAX_STATE_CHARS = 20_000
SUPPORTED_TYPES = ("choice",)


class EnvelopeError(ValueError):
    """The request is not a valid ``v1/systemone`` envelope."""


@dataclass(frozen=True)
class JudgeQuestion:
    state: str
    model: str
    question_id: str
    instructions: str
    criteria: dict[str, str]


def _text(value: Any, name: str, *, max_chars: int, required: bool = True) -> str:
    if value is None and not required:
        return ""
    if not isinstance(value, str):
        raise EnvelopeError(f"{name} must be a string")
    text = value.strip()
    if required and not text:
        raise EnvelopeError(f"{name} must be non-empty")
    if len(text) > max_chars:
        raise EnvelopeError(f"{name} exceeds {max_chars} characters")
    return text


def parse_request(payload: Any) -> JudgeQuestion:
    if not isinstance(payload, Mapping):
        raise EnvelopeError("request body must be a JSON object")
    state = _text(payload.get("state"), "state", max_chars=MAX_STATE_CHARS)
    model = _text(payload.get("model", "local"), "model", max_chars=200, required=False) or "local"
    questions = payload.get("questions")
    if not isinstance(questions, Mapping) or not questions:
        raise EnvelopeError("questions must be a non-empty object")
    if len(questions) != 1:
        # The client sends exactly one question per call; reject rather than
        # silently answering only the first one.
        raise EnvelopeError("exactly one question is supported per request")
    question_id, question = next(iter(questions.items()))
    if not isinstance(question_id, str) or not question_id:
        raise EnvelopeError("question id must be a non-empty string")
    if not isinstance(question, Mapping):
        raise EnvelopeError(f"question {question_id!r} must be an object")
    qtype = question.get("type")
    if qtype not in SUPPORTED_TYPES:
        raise EnvelopeError(
            f"unsupported question type {qtype!r}; supported: {', '.join(SUPPORTED_TYPES)}"
        )
    instructions = _text(
        question.get("instructions", ""), "instructions", max_chars=8_000, required=False
    )
    criteria_raw = question.get("criteria")
    if not isinstance(criteria_raw, Mapping) or not criteria_raw:
        raise EnvelopeError("criteria must be a non-empty object")
    criteria: dict[str, str] = {}
    for label, description in criteria_raw.items():
        if not isinstance(label, str) or not label:
            raise EnvelopeError("criterion labels must be non-empty strings")
        if label in criteria:
            raise EnvelopeError(f"duplicate criterion label {label!r}")
        criteria[label] = _text(description, f"criteria[{label}]", max_chars=2_000)
    return JudgeQuestion(
        state=state,
        model=model,
        question_id=question_id,
        instructions=instructions,
        criteria=criteria,
    )


def normalize(scores: Mapping[str, float], labels: list[str]) -> dict[str, float]:
    """Clamp, renormalise and return a distribution over exactly ``labels``."""
    values: dict[str, float] = {}
    for label in labels:
        raw = scores.get(label, 0.0)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = 0.0
        if not math.isfinite(value) or value < 0:
            value = 0.0
        values[label] = value
    total = sum(values.values())
    if total <= 0:
        uniform = 1.0 / len(labels)
        return {label: uniform for label in labels}
    return {label: value / total for label, value in values.items()}


def build_answer(
    question: JudgeQuestion,
    scores: Mapping[str, float],
    *,
    usage: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    labels = list(question.criteria)
    probabilities = normalize(scores, labels)
    # Stable argmax: ties resolve to the first declared criterion.
    choice = max(labels, key=lambda label: (probabilities[label], -labels.index(label)))
    confidence = probabilities[choice]
    return {
        "answers": {
            question.question_id: {
                "choice": choice,
                "confidence": confidence,
                "probabilities": probabilities,
            }
        },
        "usage": dict(usage or {}),
    }
