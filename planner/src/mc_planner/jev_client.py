"""Typed judge transport (``v1/systemone`` envelope).

Request (spec 9.1)::

    {"state": "...", "model": "jev-latest",
     "questions": {"answer": {"type": "choice", "instructions": "...",
                               "criteria": {"follow": "...", "other": "..."}}}}

Response::

    {"answers": {"answer": {"choice": "follow", "confidence": 0.8,
                             "probabilities": {"follow": 0.9, "other": 0.1}}},
     "usage": {"prompt_tokens": 100, "completion_tokens": 20}}

The client validates that the distribution exactly covers the candidates, that
every probability is finite in 0..1 and sums to 1 +/- 0.001, and that the chosen
label is an argmax.  Temperature scaling is done by the caller so this module
stays transport-only.  It never retries and never switches endpoints; a bad
response raises :class:`TypedJudgeError` and the coordinator escalates to L3.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import httpx

PROBABILITY_SUM_TOLERANCE = 0.001
DEFAULT_JEV_BASE_URL = "https://api.typesafe.ai"
DEFAULT_JEV_MODEL = "jev-latest"
DEFAULT_JEV_ENDPOINT = "v1/systemone"
DEFAULT_TIMEOUT_S = 2.0


class TypedJudgeError(RuntimeError):
    """The typed judge could not be reached or returned an invalid answer."""


@dataclass
class TypedJudgeResult:
    choice: str
    confidence: float
    probabilities: dict[str, float]
    score: float | None
    noul: float | None
    reported_score: float | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)


def _finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def join_endpoint(base_url: str, endpoint: str) -> str:
    """Join the typed endpoint, preserving a base URL path prefix."""
    base = base_url.strip().rstrip("/")
    endpoint = (endpoint or "").strip()
    if endpoint.startswith("http://") or endpoint.startswith("https://"):
        return endpoint
    endpoint = endpoint.lstrip("/")
    return f"{base}/{endpoint}" if endpoint else base


def temperature_scaled_score(
    probabilities: Mapping[str, float],
    choice: str,
    temperature: float | None,
) -> float:
    """``softmax(log(p)/T)[choice]`` with a max-logit shift for stability.

    ``p == 0`` stays at zero, and T <= 0 (or unset) returns the raw chosen
    probability, matching the documented behaviour.
    """
    if choice not in probabilities:
        raise TypedJudgeError(f"choice {choice!r} is not in the distribution")
    raw = float(probabilities[choice])
    if temperature is None or temperature <= 0:
        return raw
    logits = {
        label: (math.log(p) / temperature if p and p > 0 else float("-inf"))
        for label, p in probabilities.items()
    }
    finite = [value for value in logits.values() if math.isfinite(value)]
    if not finite:
        return raw
    shift = max(finite)
    weights = {
        label: (math.exp(value - shift) if math.isfinite(value) else 0.0)
        for label, value in logits.items()
    }
    total = sum(weights.values())
    if total <= 0:
        return raw
    return weights[choice] / total


def validate_distribution(
    probabilities: Any, candidates: Sequence[str], choice: str
) -> dict[str, float]:
    """Validate exact coverage, range and sum; then require ``choice`` argmax."""
    if not isinstance(probabilities, Mapping):
        raise TypedJudgeError("answer lacks a probabilities object")
    expected = set(candidates)
    actual = set(probabilities)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise TypedJudgeError(
            f"distribution does not cover candidates (missing={missing}, extra={extra})"
        )
    cleaned: dict[str, float] = {}
    for label, value in probabilities.items():
        if not _finite(value) or not 0.0 <= float(value) <= 1.0:
            raise TypedJudgeError(f"probability for {label!r} is not finite in 0..1")
        cleaned[label] = float(value)
    total = sum(cleaned.values())
    if abs(total - 1.0) > PROBABILITY_SUM_TOLERANCE:
        raise TypedJudgeError(f"probabilities sum to {total}, expected 1 +/- 0.001")
    best = max(cleaned.values())
    if cleaned[choice] < best - 1e-9:
        raise TypedJudgeError(
            f"choice {choice!r} is not an argmax of the distribution"
        )
    return cleaned


class TypedJudgeClient:
    """Single-shot typed judge client (2 s default timeout)."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_JEV_BASE_URL,
        endpoint: str = DEFAULT_JEV_ENDPOINT,
        api_key: str | None = None,
        model: str = DEFAULT_JEV_MODEL,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        transport: httpx.BaseTransport | None = None,
        wall_clock=time.monotonic,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty string")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        self.base_url = base_url.strip()
        self.endpoint = endpoint
        self.model = model.strip()
        self._api_key = (api_key or "").strip()
        self.timeout_s = float(timeout_s)
        self._transport = transport
        self._wall_clock = wall_clock
        self._client: httpx.Client | None = None

    def endpoint_url(self) -> str:
        return join_endpoint(self.base_url, self.endpoint)

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                transport=self._transport,
                timeout=httpx.Timeout(self.timeout_s),
                follow_redirects=False,
                trust_env=False,
            )
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def __repr__(self) -> str:  # never expose the key
        return (
            f"TypedJudgeClient(base_url={self.base_url!r}, model={self.model!r}, "
            f"endpoint={self.endpoint!r}, key={'set' if self._api_key else 'unset'})"
        )

    def build_body(
        self,
        state: str,
        criteria: Mapping[str, str],
        *,
        instructions: str | None = None,
    ) -> dict[str, Any]:
        return {
            "state": state,
            "model": self.model,
            "questions": {
                "answer": {
                    "type": "choice",
                    "instructions": instructions or "选择已绑定动作之一或 other；只输出该信封。",
                    "criteria": dict(criteria),
                }
            },
        }

    def decide(
        self,
        *,
        state: str,
        criteria: Mapping[str, str],
        instructions: str | None = None,
        deadline: float | None = None,
        temperature: float | None = None,
    ) -> TypedJudgeResult:
        if not isinstance(state, str) or not state.strip():
            raise TypedJudgeError("typed judge needs a non-empty state")
        if not criteria:
            raise TypedJudgeError("typed judge needs at least one candidate")
        body = self.build_body(state, criteria, instructions=instructions)
        timeout = self.timeout_s
        if deadline is not None:
            remaining = deadline - self._wall_clock()
            if remaining <= 0:
                raise TypedJudgeError("typed judge deadline already elapsed")
            timeout = min(timeout, remaining)
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        started = self._wall_clock()
        try:
            response = self._http().post(
                self.endpoint_url(), json=body, headers=headers, timeout=max(0.001, timeout)
            )
        except httpx.TimeoutException as exc:
            raise TypedJudgeError("typed judge timed out") from exc
        except httpx.TransportError as exc:
            raise TypedJudgeError(
                f"typed judge transport error ({exc.__class__.__name__})"
            ) from exc
        status = response.status_code
        if status != 200:
            raise TypedJudgeError(f"typed judge returned HTTP {status}")
        try:
            payload = response.json()
        except ValueError as exc:
            raise TypedJudgeError("typed judge returned invalid JSON") from exc
        if not isinstance(payload, Mapping):
            raise TypedJudgeError("typed judge returned a non-object body")
        answers = payload.get("answers")
        answer = answers.get("answer") if isinstance(answers, Mapping) else None
        if not isinstance(answer, Mapping):
            raise TypedJudgeError("typed judge response lacks answers.answer")
        choice = answer.get("choice")
        if not isinstance(choice, str) or choice not in criteria:
            raise TypedJudgeError("typed judge choice is not one of the candidates")
        probabilities = validate_distribution(answer.get("probabilities"), list(criteria), choice)
        confidence = answer.get("confidence", probabilities[choice])
        if not _finite(confidence) or not 0.0 <= float(confidence) <= 1.0:
            raise TypedJudgeError("typed judge confidence is not finite in 0..1")
        score = answer.get("score")
        if score is not None and (not _finite(score) or not 0.0 <= float(score) <= 10.0):
            raise TypedJudgeError("typed judge score is not finite in 0..10")
        noul = answer.get("noul")
        if noul is not None and (not _finite(noul) or not 0.0 <= float(noul) <= 1.0):
            raise TypedJudgeError("typed judge noul is not finite in 0..1")
        usage = payload.get("usage")
        usage_dict = dict(usage) if isinstance(usage, Mapping) else {}
        latency_ms = (self._wall_clock() - started) * 1000.0
        # The contract's score is q_choice from temperature scaling, not the
        # provider's own score legend; the latter is preserved for diagnostics.
        scaled = temperature_scaled_score(probabilities, choice, temperature)
        return TypedJudgeResult(
            choice=choice,
            confidence=float(confidence),
            probabilities=probabilities,
            score=scaled,
            noul=float(noul) if noul is not None else None,
            reported_score=float(score) if score is not None else None,
            usage=usage_dict,
            latency_ms=latency_ms,
            raw=dict(payload),
        )


__all__ = [
    "TypedJudgeClient",
    "TypedJudgeResult",
    "TypedJudgeError",
    "join_endpoint",
    "validate_distribution",
    "temperature_scaled_score",
    "PROBABILITY_SUM_TOLERANCE",
    "DEFAULT_JEV_BASE_URL",
    "DEFAULT_JEV_MODEL",
    "DEFAULT_JEV_ENDPOINT",
    "DEFAULT_TIMEOUT_S",
]
