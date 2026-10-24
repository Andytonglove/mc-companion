"""Model client tests: deadline, retries, Retry-After, budget settlement."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from email.utils import format_datetime

import httpx
import pytest

from mc_planner.arbiter.budget import BudgetLedger, PriceTable
from mc_planner.model_client import (
    ModelAuthError,
    ModelBudgetError,
    ModelClient,
    ModelDeadlineExceeded,
    ModelHTTPError,
    ModelProtocolError,
    ModelTransportError,
    build_chat_body,
    parse_retry_after,
)

MESSAGES = [{"role": "user", "content": "hello"}]


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += max(0.0, seconds)


def ok_response(content: str = "[]", usage=None) -> httpx.Response:
    body = {"choices": [{"message": {"role": "assistant", "content": content}}]}
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(200, json=body)


class Transport:
    """MockTransport plus a call counter, with a scripted response list."""

    def __init__(self, *items) -> None:
        self.items = list(items)
        self.requests: list[httpx.Request] = []
        self._transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.items.pop(0) if len(self.items) > 1 else self.items[0]
        if isinstance(item, Exception):
            raise item
        return item

    @property
    def calls(self) -> int:
        return len(self.requests)

    def body(self, index: int = 0) -> dict:
        return json.loads(self.requests[index].content)


def make_client(transport: Transport, clock: FakeClock | None = None, **kwargs) -> ModelClient:
    clock = clock or FakeClock()
    return ModelClient(
        base_url=kwargs.pop("base_url", "https://example.test/api/v1"),
        model=kwargs.pop("model", "test-model"),
        transport=transport._transport,
        clock=clock.monotonic,
        sleep=clock.sleep,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# URL / body / headers
# ---------------------------------------------------------------------------


def test_endpoint_preserves_prefix_and_does_not_double_join():
    client = ModelClient(base_url="https://example.test/api/v1/", model="m")
    assert client.endpoint() == "https://example.test/api/v1/chat/completions"
    client = ModelClient(base_url="https://example.test/api/v1/chat/completions", model="m")
    assert client.endpoint() == "https://example.test/api/v1/chat/completions"


def test_body_is_non_streaming_temperature_zero():
    transport = Transport(ok_response())
    client = make_client(transport, thinking="disabled")
    client.complete(MESSAGES, max_tokens=700, deadline=1000 + 10)
    body = transport.body()
    assert body["model"] == "test-model"
    assert body["temperature"] == 0.0
    assert body["max_tokens"] == 700
    assert body["stream"] is False
    assert body["messages"] == [{"role": "user", "content": "hello"}]
    assert body["thinking"] == {"type": "disabled"}


def test_thinking_is_absent_when_not_configured():
    transport = Transport(ok_response())
    make_client(transport).complete(MESSAGES, max_tokens=10, deadline=1010)
    assert "thinking" not in transport.body()


def test_build_chat_body_rejects_bad_max_tokens():
    with pytest.raises(ValueError):
        build_chat_body(model="m", messages=MESSAGES, max_tokens=0)
    with pytest.raises(ValueError):
        build_chat_body(model="m", messages=MESSAGES, max_tokens=True)


def test_authorization_header_present_only_with_key():
    transport = Transport(ok_response())
    make_client(transport).complete(MESSAGES, max_tokens=10, deadline=1010)
    assert "authorization" not in {key.lower() for key in transport.requests[0].headers}
    transport = Transport(ok_response())
    make_client(transport, api_key="secret-key").complete(MESSAGES, max_tokens=10, deadline=1010)
    assert transport.requests[0].headers["authorization"] == "Bearer secret-key"


def test_repr_never_contains_the_key():
    client = ModelClient(base_url="https://x", model="m", api_key="super-secret")
    assert "super-secret" not in repr(client)
    assert "key=set" in repr(client)


def test_invalid_client_configuration_is_rejected():
    with pytest.raises(ValueError):
        ModelClient(base_url="", model="m")
    with pytest.raises(ValueError):
        ModelClient(base_url="https://x", model="")
    with pytest.raises(ValueError):
        ModelClient(base_url="https://x", model="m", thinking="high")


# ---------------------------------------------------------------------------
# Success paths
# ---------------------------------------------------------------------------


def test_success_extracts_only_choices0_message_content():
    transport = Transport(
        ok_response("plan", usage={"prompt_tokens": 12, "completion_tokens": 3})
    )
    result = make_client(transport).complete(MESSAGES, max_tokens=50, deadline=1010)
    assert result.content == "plan"
    assert result.usage == {"prompt_tokens": 12, "completion_tokens": 3}
    assert result.attempts == 1
    assert result.status_code == 200
    assert result.latency_ms >= 0


def test_invalid_usage_is_not_trusted_but_content_is_used():
    transport = Transport(ok_response("[]", usage={"prompt_tokens": "12"}))
    result = make_client(transport).complete(MESSAGES, max_tokens=50, deadline=1010)
    assert result.content == "[]"
    assert result.usage == {}


def test_non_string_content_is_a_protocol_error_without_retry():
    transport = Transport(
        httpx.Response(200, json={"choices": [{"message": {"content": ["not", "text"]}}]})
    )
    with pytest.raises(ModelProtocolError):
        make_client(transport).complete(MESSAGES, max_tokens=10, deadline=1010)
    assert transport.calls == 1


def test_missing_choices_is_a_protocol_error():
    transport = Transport(httpx.Response(200, json={"choices": []}))
    with pytest.raises(ModelProtocolError):
        make_client(transport).complete(MESSAGES, max_tokens=10, deadline=1010)


def test_invalid_json_is_a_protocol_error_without_retry():
    transport = Transport(httpx.Response(200, text="not json"))
    with pytest.raises(ModelProtocolError):
        make_client(transport).complete(MESSAGES, max_tokens=10, deadline=1010)
    assert transport.calls == 1


# ---------------------------------------------------------------------------
# Retry matrix
# ---------------------------------------------------------------------------


def test_401_is_never_retried():
    transport = Transport(httpx.Response(401, json={"error": "bad key"}))
    with pytest.raises(ModelAuthError) as info:
        make_client(transport).complete(MESSAGES, max_tokens=10, deadline=1010)
    assert info.value.status == 401
    assert transport.calls == 1


def test_429_is_retried_once_with_default_delay():
    clock = FakeClock()
    transport = Transport(httpx.Response(429, json={}), ok_response())
    result = make_client(transport, clock=clock).complete(MESSAGES, max_tokens=10, deadline=1010)
    assert result.content == "[]"
    assert result.attempts == 2
    assert transport.calls == 2
    assert clock.sleeps == [pytest.approx(0.1)]


def test_429_twice_stops_after_one_retry():
    transport = Transport(httpx.Response(429, json={}))
    with pytest.raises(ModelHTTPError) as info:
        make_client(transport).complete(MESSAGES, max_tokens=10, deadline=1010)
    assert info.value.status == 429
    assert info.value.attempts == 2
    assert transport.calls == 2


def test_retry_after_seconds_is_honoured():
    clock = FakeClock()
    transport = Transport(
        httpx.Response(429, headers={"Retry-After": "1.5"}, json={}), ok_response()
    )
    make_client(transport, clock=clock).complete(MESSAGES, max_tokens=10, deadline=1010)
    assert clock.sleeps == [pytest.approx(1.5)]


def test_retry_after_http_date_is_parsed_to_seconds():
    wall_now = 1_700_000_000.0
    when = datetime.fromtimestamp(wall_now + 120, tz=timezone.utc)
    header = format_datetime(when, usegmt=True)
    assert parse_retry_after(header, wall_now=wall_now) == pytest.approx(120, abs=1)
    assert parse_retry_after("2.5", wall_now=wall_now) == pytest.approx(2.5)
    assert parse_retry_after(None, wall_now=wall_now) == pytest.approx(0.1)
    assert parse_retry_after("garbage", wall_now=wall_now) == pytest.approx(0.1)
    past = format_datetime(
        datetime.fromtimestamp(wall_now - 120, tz=timezone.utc), usegmt=True
    )
    assert parse_retry_after(past, wall_now=wall_now) == 0.0


def test_retry_after_beyond_deadline_fails_without_retry():
    clock = FakeClock()
    transport = Transport(httpx.Response(429, headers={"Retry-After": "30"}, json={}))
    with pytest.raises(ModelDeadlineExceeded):
        make_client(transport, clock=clock).complete(MESSAGES, max_tokens=10, deadline=clock.now + 5)
    assert transport.calls == 1
    assert clock.sleeps == []


def test_408_is_retried_once():
    clock = FakeClock()
    transport = Transport(httpx.Response(408, json={}), ok_response("ok"))
    result = make_client(transport, clock=clock).complete(MESSAGES, max_tokens=10, deadline=1010)
    assert result.content == "ok"
    assert transport.calls == 2
    assert clock.sleeps == [pytest.approx(0.1)]


def test_500_is_retried_once():
    clock = FakeClock()
    transport = Transport(httpx.Response(503, json={}), ok_response("ok"))
    result = make_client(transport, clock=clock).complete(MESSAGES, max_tokens=10, deadline=1010)
    assert result.content == "ok"
    assert transport.calls == 2


def test_400_is_not_retried():
    transport = Transport(httpx.Response(400, json={"error": "bad request"}))
    with pytest.raises(ModelHTTPError) as info:
        make_client(transport).complete(MESSAGES, max_tokens=10, deadline=1010)
    assert info.value.retryable is False
    assert transport.calls == 1


def test_redirect_is_rejected_not_followed():
    transport = Transport(
        httpx.Response(302, headers={"Location": "https://evil.test/"}),
    )
    with pytest.raises(ModelHTTPError) as info:
        make_client(transport).complete(MESSAGES, max_tokens=10, deadline=1010)
    assert info.value.status == 302
    assert transport.calls == 1


def test_transport_error_is_retried_once():
    clock = FakeClock()
    transport = Transport(httpx.ConnectError("boom"), ok_response())
    result = make_client(transport, clock=clock).complete(MESSAGES, max_tokens=10, deadline=1010)
    assert result.content == "[]"
    assert transport.calls == 2


def test_transport_error_twice_raises_transport_error():
    transport = Transport(httpx.ConnectError("boom"))
    with pytest.raises(ModelTransportError):
        make_client(transport).complete(MESSAGES, max_tokens=10, deadline=1010)
    assert transport.calls == 2


def test_timeout_exception_is_retried_once():
    clock = FakeClock()
    transport = Transport(httpx.ReadTimeout("slow"), ok_response())
    result = make_client(transport, clock=clock).complete(MESSAGES, max_tokens=10, deadline=1010)
    assert result.attempts == 2


# ---------------------------------------------------------------------------
# Deadline and attempt caps
# ---------------------------------------------------------------------------


def test_expired_deadline_makes_no_request():
    transport = Transport(ok_response())
    with pytest.raises(ModelDeadlineExceeded):
        make_client(transport).complete(MESSAGES, max_tokens=10, deadline=999)
    assert transport.calls == 0


def test_max_attempts_cannot_exceed_the_client_policy():
    transport = Transport(httpx.Response(500, json={}))
    with pytest.raises(ModelHTTPError):
        make_client(transport).complete(MESSAGES, max_tokens=10, deadline=1010, max_attempts=5)
    assert transport.calls == 2


def test_max_attempts_one_disables_retry():
    transport = Transport(httpx.Response(429, headers={"Retry-After": "0"}, json={}))
    with pytest.raises(ModelHTTPError):
        make_client(transport).complete(MESSAGES, max_tokens=10, deadline=1010, max_attempts=1)
    assert transport.calls == 1


def test_max_attempts_zero_is_a_deadline_error_without_request():
    transport = Transport(ok_response())
    with pytest.raises(ModelDeadlineExceeded):
        make_client(transport).complete(MESSAGES, max_tokens=10, deadline=1010, max_attempts=0)
    assert transport.calls == 0


def test_per_request_timeout_never_exceeds_remaining_deadline():
    clock = FakeClock()
    response = ok_response()

    class CapturingHTTP:
        def __init__(self):
            self.timeouts = []

        def post(self, url, json=None, headers=None, timeout=None):
            self.timeouts.append(timeout)
            return response

        def close(self):
            pass

    client = make_client(Transport(response), clock=clock)
    fake_http = CapturingHTTP()
    client._client = fake_http
    client.complete(MESSAGES, max_tokens=10, deadline=clock.now + 3)
    assert fake_http.timeouts[0] <= 3


# ---------------------------------------------------------------------------
# Budget settlement and limiter integration
# ---------------------------------------------------------------------------


def priced_budget(limit=1.0, clock=None):
    return BudgetLedger(
        limit_usd=limit,
        prices=PriceTable({"test-model": (0.5, 1.5)}, default=(0.5, 1.5)),
        clock=clock or FakeClock().monotonic,
    )


def test_success_settles_actual_usage():
    budget = priced_budget()
    transport = Transport(
        ok_response("[]", usage={"prompt_tokens": 1000, "completion_tokens": 500})
    )
    make_client(transport, budget=budget).complete(MESSAGES, max_tokens=50, deadline=1010)
    expected = (1000 * 0.5 + 500 * 1.5) / 1_000_000
    assert budget.rolling_spent_usd() == pytest.approx(expected)
    assert budget.inflight_usd() == 0
    assert budget.attempts == 1


def test_failed_attempts_are_charged_conservatively():
    budget = priced_budget()
    transport = Transport(httpx.Response(500, json={}))
    with pytest.raises(ModelHTTPError):
        make_client(transport, budget=budget).complete(MESSAGES, max_tokens=50, deadline=1010)
    assert budget.rolling_spent_usd() > 0
    assert budget.attempts == 2
    assert budget.inflight_usd() == 0


def test_401_is_also_charged():
    budget = priced_budget()
    transport = Transport(httpx.Response(401, json={}))
    with pytest.raises(ModelAuthError):
        make_client(transport, budget=budget).complete(MESSAGES, max_tokens=50, deadline=1010)
    assert budget.rolling_spent_usd() > 0


def test_budget_exhaustion_prevents_the_http_request():
    budget = priced_budget(limit=1e-9)
    transport = Transport(ok_response())
    with pytest.raises(ModelBudgetError):
        make_client(transport, budget=budget).complete(MESSAGES, max_tokens=50, deadline=1010)
    assert transport.calls == 0


def test_invalid_usage_falls_back_to_the_conservative_estimate():
    budget = priced_budget()
    transport = Transport(ok_response("[]", usage={"prompt_tokens": True, "completion_tokens": 1}))
    make_client(transport, budget=budget).complete(MESSAGES, max_tokens=50, deadline=1010)
    assert budget.rolling_spent_usd() > 0


class CountingLimiter:
    def __init__(self):
        self.acquired = 0
        self.released = 0

    def acquire(self, deadline=None):
        self.acquired += 1

    def release(self):
        self.released += 1


def test_limiter_is_acquired_and_released_around_each_attempt():
    limiter = CountingLimiter()
    transport = Transport(ok_response())
    make_client(transport, limiter=limiter).complete(MESSAGES, max_tokens=10, deadline=1010)
    assert limiter.acquired == 1 and limiter.released == 1


def test_limiter_is_released_after_a_failed_attempt():
    limiter = CountingLimiter()
    transport = Transport(httpx.Response(500, json={}))
    with pytest.raises(ModelHTTPError):
        make_client(transport, limiter=limiter).complete(MESSAGES, max_tokens=10, deadline=1010)
    assert limiter.acquired == limiter.released == 2


def test_close_releases_the_http_client():
    client = make_client(Transport(ok_response()))
    client.complete(MESSAGES, max_tokens=10, deadline=1010)
    client.close()
    assert client._client is None
