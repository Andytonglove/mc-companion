"""OpenAI-compatible chat transport with the spec 8.5 retry/deadline policy.

Contract highlights:

* ``/chat/completions`` is appended to the configured base URL, preserving any
  prefix such as ``/api/v1``; it is never re-joined or stripped.
* The request is non-streaming, ``temperature=0``, and only
  ``choices[0].message.content`` (a string) is consumed.  ``response_format`` is
  not required or sent.
* An optional ``thinking`` object is sent only when explicitly configured as
  ``enabled`` or ``disabled``.
* ``401`` is never retried; ``408``/``429``/``5xx``/transport errors are retried
  at most **once**, honouring ``Retry-After`` (seconds or HTTP-date, default
  0.1 s) and never exceeding the remaining deadline.  There is no key rotation
  and no endpoint switching.
* Every HTTP attempt reserves budget atomically before it is sent and settles
  afterwards; a failed attempt is charged conservatively, because the upstream
  provider may still bill it.  The prompt estimate is ``UTF-8 body bytes + 128``
  and the completion estimate is the output cap - not a tokenizer.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from typing import Any, Mapping, Sequence

import httpx

from .arbiter.budget import (
    BudgetExceeded,
    BudgetLedger,
    InferenceLimiter,
    RateLimitError,
    Reservation,
    valid_usage,
)

RETRYABLE_STATUS = frozenset({408, 429})
DEFAULT_RETRY_AFTER_S = 0.1
DEFAULT_MAX_ATTEMPTS = 2


class ModelError(RuntimeError):
    """Base error with a stable machine-readable ``category``."""

    category = "model"

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        retryable: bool = False,
        attempts: int = 0,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.attempts = attempts


class ModelAuthError(ModelError):
    category = "auth"


class ModelHTTPError(ModelError):
    category = "http"


class ModelTransportError(ModelError):
    category = "transport"


class ModelProtocolError(ModelError):
    category = "protocol"


class ModelDeadlineExceeded(ModelError):
    category = "deadline"


class ModelBudgetError(ModelError):
    category = "budget"


class ModelCancelled(ModelError):
    category = "cancelled"


@dataclass
class ModelResult:
    content: str
    usage: dict[str, Any]
    latency_ms: float
    attempts: int
    model: str
    status_code: int
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def prompt_tokens(self) -> int | None:
        value = self.usage.get("prompt_tokens")
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    @property
    def completion_tokens(self) -> int | None:
        value = self.usage.get("completion_tokens")
        return value if isinstance(value, int) and not isinstance(value, bool) else None


def build_chat_body(
    *,
    model: str,
    messages: Sequence[Mapping[str, Any]],
    max_tokens: int,
    temperature: float = 0.0,
    thinking: str | None = None,
) -> dict[str, Any]:
    """Build the exact request body (also used for budget byte estimates)."""
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
        raise ValueError("messages must be a sequence of message objects")
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")
    body: dict[str, Any] = {
        "model": model,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "messages": [
            {"role": str(message.get("role")), "content": message.get("content")}
            for message in messages
        ],
        "stream": False,
    }
    if thinking in ("enabled", "disabled"):
        body["thinking"] = {"type": thinking}
    return body


def parse_retry_after(value: str | None, *, wall_now: float | None = None) -> float:
    """Parse ``Retry-After`` as seconds or an HTTP-date; default 0.1 seconds."""
    if value is None:
        return DEFAULT_RETRY_AFTER_S
    text = value.strip()
    if not text:
        return DEFAULT_RETRY_AFTER_S
    try:
        seconds = float(text)
    except ValueError:
        seconds = None
    if seconds is not None:
        if seconds < 0 or seconds != seconds or seconds in (float("inf"),):
            return DEFAULT_RETRY_AFTER_S
        return min(seconds, 86400.0)
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return DEFAULT_RETRY_AFTER_S
    if when is None:
        return DEFAULT_RETRY_AFTER_S
    now = wall_now if wall_now is not None else time.time()
    try:
        delta = when.timestamp() - now
    except (OverflowError, OSError, ValueError):
        return DEFAULT_RETRY_AFTER_S
    if delta < 0:
        return 0.0
    return min(delta, 86400.0)


class ModelClient:
    """One configured OpenAI-compatible endpoint (no fallback endpoints)."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_s: float = 10.0,
        thinking: str | None = None,
        budget: BudgetLedger | None = None,
        limiter: InferenceLimiter | None = None,
        transport: httpx.BaseTransport | None = None,
        clock=time.monotonic,
        wall_clock=time.time,
        sleep=time.sleep,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty string")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if thinking not in (None, "", "enabled", "disabled"):
            raise ValueError("thinking must be one of enabled|disabled|empty")
        self.base_url = base_url.strip()
        self.model = model.strip()
        self._api_key = (api_key or "").strip()
        self.timeout_s = float(timeout_s)
        self.thinking = thinking or None
        self.budget = budget
        self.limiter = limiter
        self._clock = clock
        self._wall_clock = wall_clock
        self._sleep = sleep
        self.max_attempts = max(1, int(max_attempts))
        self._transport = transport
        self._client: httpx.Client | None = None

    # -- HTTP plumbing ------------------------------------------------------
    def endpoint(self) -> str:
        base = self.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return base + "/chat/completions"

    def _http(self) -> httpx.Client:
        if self._client is None:
            timeout = httpx.Timeout(self.timeout_s)
            self._client = httpx.Client(
                transport=self._transport,
                follow_redirects=False,
                timeout=timeout,
            )
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> "ModelClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __repr__(self) -> str:  # never expose the key
        return (
            f"ModelClient(base_url={self.base_url!r}, model={self.model!r}, "
            f"thinking={self.thinking!r}, key={'set' if self._api_key else 'unset'})"
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    # -- main call ----------------------------------------------------------
    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int,
        deadline: float,
        temperature: float = 0.0,
        max_attempts: int | None = None,
    ) -> ModelResult:
        """Send one non-streaming chat completion within an absolute deadline.

        ``deadline`` is a monotonic timestamp (``time.monotonic()`` scale).
        ``max_attempts`` caps this call at the *command-level* admission budget;
        it never exceeds the client's own retry policy.
        """
        body = build_chat_body(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            thinking=self.thinking,
        )
        body_bytes = len(
            json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        )
        allowed = self.max_attempts if max_attempts is None else max_attempts
        allowed = max(0, min(self.max_attempts, int(allowed)))
        if allowed <= 0:
            raise ModelDeadlineExceeded(
                "no model admission budget left for this command", attempts=0
            )

        clock = self._clock
        started = clock()
        last_error: ModelError | None = None
        attempt = 0
        while attempt < allowed:
            remaining = deadline - clock()
            if remaining <= 0:
                raise ModelDeadlineExceeded(
                    "planning deadline exceeded before the model request",
                    attempts=attempt,
                )
            attempt += 1
            reservation: Reservation | None = None
            if self.budget is not None:
                try:
                    reservation = self.budget.reserve(
                        model=self.model,
                        prompt_tokens=body_bytes + 128,
                        completion_tokens=max_tokens,
                    )
                except BudgetExceeded as exc:
                    raise ModelBudgetError(str(exc), attempts=attempt) from exc
            acquired = False
            if self.limiter is not None:
                try:
                    self.limiter.acquire(deadline)
                    acquired = True
                except RateLimitError as exc:
                    self._settle(reservation, None, "rate_limited")
                    raise ModelBudgetError(
                        f"inference limiter refused the request: {exc}",
                        retryable=False,
                        attempts=attempt,
                    ) from exc
            try:
                per_attempt_timeout = max(0.001, min(self.timeout_s, deadline - clock()))
                try:
                    response = self._http().post(
                        self.endpoint(),
                        json=body,
                        headers=self._headers(),
                        timeout=per_attempt_timeout,
                    )
                except httpx.TimeoutException as exc:
                    self._settle(reservation, None, "timeout")
                    last_error = ModelDeadlineExceeded(
                        f"model request timed out: {exc.__class__.__name__}",
                        attempts=attempt,
                    )
                    if attempt >= allowed or deadline - clock() <= DEFAULT_RETRY_AFTER_S:
                        raise last_error from exc
                    self._sleep(min(DEFAULT_RETRY_AFTER_S, deadline - clock()))
                    continue
                except httpx.TransportError as exc:
                    self._settle(reservation, None, "transport")
                    last_error = ModelTransportError(
                        f"transport error: {exc.__class__.__name__}",
                        retryable=True,
                        attempts=attempt,
                    )
                    if attempt >= allowed:
                        raise last_error from exc
                    wait = DEFAULT_RETRY_AFTER_S
                    if wait >= deadline - clock():
                        raise ModelDeadlineExceeded(
                            "no deadline room to retry the transport error",
                            attempts=attempt,
                        ) from exc
                    self._sleep(wait)
                    continue
            finally:
                if acquired and self.limiter is not None:
                    self.limiter.release()

            status = response.status_code
            if status == 401:
                self._settle(reservation, None, "auth")
                raise ModelAuthError(
                    "model endpoint rejected the API key (401); not retried",
                    status=status,
                    attempts=attempt,
                )
            if 300 <= status < 400:
                self._settle(reservation, None, f"http_{status}")
                raise ModelHTTPError(
                    f"model endpoint redirected ({status}); redirects are disabled",
                    status=status,
                    retryable=False,
                    attempts=attempt,
                )
            if status in RETRYABLE_STATUS or 500 <= status <= 599:
                self._settle(reservation, None, f"http_{status}")
                retry_after = parse_retry_after(
                    response.headers.get("retry-after"), wall_now=self._wall_clock()
                )
                if attempt >= allowed:
                    raise ModelHTTPError(
                        f"model request failed with HTTP {status} after {attempt} attempt(s)",
                        status=status,
                        retryable=True,
                        attempts=attempt,
                    )
                remaining = deadline - clock()
                if retry_after >= remaining:
                    raise ModelDeadlineExceeded(
                        f"Retry-After {retry_after:.3f}s exceeds the remaining deadline",
                        status=status,
                        attempts=attempt,
                    )
                self._sleep(retry_after)
                continue
            if not 200 <= status < 300:
                self._settle(reservation, None, f"http_{status}")
                raise ModelHTTPError(
                    f"model request rejected with HTTP {status}",
                    status=status,
                    retryable=False,
                    attempts=attempt,
                )

            try:
                payload = response.json()
            except ValueError as exc:
                self._settle(reservation, None, "bad_json")
                raise ModelProtocolError(
                    "model response was not JSON", status=status, attempts=attempt
                ) from exc
            if not isinstance(payload, Mapping):
                self._settle(reservation, None, "bad_json")
                raise ModelProtocolError(
                    "model response was not a JSON object", status=status, attempts=attempt
                )
            content, usage = self._extract_content(payload)
            if content is None:
                self._settle(reservation, None, "bad_content")
                raise ModelProtocolError(
                    "model response lacks choices[0].message.content string",
                    status=status,
                    attempts=attempt,
                )
            charge = self._settle(reservation, usage, "ok")
            latency_ms = (clock() - started) * 1000.0
            return ModelResult(
                content=content,
                usage=usage if valid_usage(usage) else {},
                latency_ms=latency_ms,
                attempts=attempt,
                model=self.model,
                status_code=status,
                raw={"usage": usage, "chargedUsd": charge, "content": content},
            )
        # Loop exhaustion (defensive; every branch above raises first).
        raise last_error or ModelHTTPError("model request failed", attempts=attempt)

    # -- helpers ------------------------------------------------------------
    def _settle(
        self,
        reservation: Reservation | None,
        usage: Mapping[str, Any] | None,
        outcome: str,
    ) -> float:
        if reservation is None or self.budget is None:
            return 0.0
        return self.budget.settle(reservation, usage=usage, outcome=outcome)

    @staticmethod
    def _extract_content(payload: Mapping[str, Any]) -> tuple[str | None, dict[str, Any]]:
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            return None, {}
        first = choices[0]
        if not isinstance(first, Mapping):
            return None, {}
        message = first.get("message")
        if not isinstance(message, Mapping):
            return None, {}
        content = message.get("content")
        usage = payload.get("usage")
        usage_dict = dict(usage) if isinstance(usage, Mapping) else {}
        if not isinstance(content, str):
            return None, usage_dict
        return content, usage_dict


__all__ = [
    "ModelClient",
    "ModelResult",
    "ModelError",
    "ModelAuthError",
    "ModelHTTPError",
    "ModelTransportError",
    "ModelProtocolError",
    "ModelDeadlineExceeded",
    "ModelBudgetError",
    "ModelCancelled",
    "build_chat_body",
    "parse_retry_after",
]
