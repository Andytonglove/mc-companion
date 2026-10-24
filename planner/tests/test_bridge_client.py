"""Bridge client tests against an in-process MockTransport fake bridge."""

from __future__ import annotations

import json

import httpx
import pytest

from mc_planner.bridge.client import (
    BridgeClient,
    BridgeHTTPError,
    BridgeProtocolError,
    BridgeUnavailable,
    PlanConflictError,
)
from mc_planner.protocol import Ack


def health_body(**overrides):
    body = {
        "ok": True,
        "schemaVersion": "1",
        "capabilities": {"plans": True, "command-claims": True},
        "sessionId": "s-1",
        "state": "idle",
        "faults": [],
    }
    body.update(overrides)
    return body


def command_page(**overrides):
    body = {
        "schemaVersion": "1",
        "sessionId": "s-1",
        "intentRevision": 2,
        "commands": [
            {
                "id": 4,
                "kind": "control",
                "text": "采集4个原木",
                "from": "Player",
                "sessionId": "s-1",
                "intentRevision": 2,
                "createdAt": 1_700_000_000_000,
                "status": "pending",
            }
        ],
        "nextCursor": 5,
        "gap": False,
    }
    body.update(overrides)
    return body


def plan_record(**overrides):
    body = {
        "schemaVersion": "1",
        "planId": "plan-x",
        "status": "accepted",
        "revision": 1,
        "steps": [],
    }
    body.update(overrides)
    return body


class FakeServer:
    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.responses: dict[str, httpx.Response] = {}
        self.default = httpx.Response(404, json={"error": "unknown route"})

    def on(self, method, path, response):
        self.responses[(method, path)] = response

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        key = (request.method, request.url.path)
        response = self.responses.get(key)
        if response is None and key[1].startswith("/plans/"):
            response = self.responses.get(("*", "/plans/:id"))
        if response is None:
            return self.default
        # A response object is reused; return a copy so streaming stays sane.
        return httpx.Response(
            response.status_code,
            content=response.content,
            headers=response.headers,
        )


def client_for(server: FakeServer) -> BridgeClient:
    return BridgeClient(
        "http://bridge.test",
        transport=httpx.MockTransport(server.handler),
        timeout_s=1.0,
    )


def test_health_parses_capabilities_and_faults():
    server = FakeServer()
    server.on("GET", "/health", httpx.Response(200, json=health_body()))
    health = client_for(server).health()
    assert health.ok
    assert health.schema_version == "1"
    assert health.capabilities == {"plans", "command-claims"}
    assert health.session_id == "s-1"
    assert health.missing_capabilities() == []


def test_health_accepts_capability_list():
    server = FakeServer()
    server.on("GET", "/health", httpx.Response(200, json=health_body(capabilities=["plans", "command-claims"])))
    assert client_for(server).health().capabilities == {"plans", "command-claims"}


def test_health_rejects_wrong_schema_version():
    server = FakeServer()
    server.on("GET", "/health", httpx.Response(200, json=health_body(schemaVersion=2)))
    with pytest.raises(BridgeProtocolError):
        client_for(server).health()


def test_health_reports_missing_capabilities():
    server = FakeServer()
    server.on("GET", "/health", httpx.Response(200, json=health_body(capabilities={"plans": True})))
    health = client_for(server).health()
    assert health.missing_capabilities() == ["command-claims"]


def test_state_observation_and_skills():
    server = FakeServer()
    server.on("GET", "/state", httpx.Response(200, json={"sessionId": "s-1", "intentRevision": 3}))
    server.on("GET", "/observation", httpx.Response(200, json={"sessionId": "s-1", "ts": 1}))
    server.on("GET", "/skills", httpx.Response(200, json={"skills": []}))
    client = client_for(server)
    assert client.state()["intentRevision"] == 3
    assert client.observation()["ts"] == 1
    assert client.skills(all=True) == {"skills": []}
    skills_request = server.requests[-1]
    assert skills_request.url.params.get("all") == "1"


def test_candidates_get_and_post_bindings():
    server = FakeServer()
    server.on(
        "GET",
        "/candidates",
        httpx.Response(200, json={"candidates": [{"skillId": "follow", "params": {}}]}),
    )
    server.on(
        "POST",
        "/candidates",
        httpx.Response(200, json={"candidates": [], "diagnoses": []}),
    )
    client = client_for(server)
    assert client.candidates()["candidates"][0]["skillId"] == "follow"
    assert client.post_candidates({"inventory": {}}) == {"candidates": [], "diagnoses": []}
    assert json.loads(server.requests[-1].content) == {"bindings": {"inventory": {}}}


def test_commands_builds_query_and_clamps_wait():
    server = FakeServer()
    server.on("GET", "/commands", httpx.Response(200, json=command_page()))
    page = client_for(server).commands(after=3, wait_ms=9999, pending=True)
    assert page.next_cursor == 5
    assert page.commands[0].command_id == 4
    params = server.requests[-1].url.params
    assert params["after"] == "3"
    assert params["waitMs"] == "1000"
    assert params["pending"] == "1"


def test_commands_rejects_negative_cursor_without_http():
    server = FakeServer()
    with pytest.raises(ValueError):
        client_for(server).commands(after=-1)
    assert server.requests == []


def test_claim_posts_identity_and_parses_envelope():
    server = FakeServer()
    record = command_page()["commands"][0]
    record["requestId"] = "request-x"
    record["status"] = "claimed"
    server.on(
        "POST",
        "/commands/4/claim",
        httpx.Response(
            200,
            json={"schemaVersion": "1", **record, "command": record, "duplicate": False},
        ),
    )
    result = client_for(server).claim_command(
        4, request_id="request-x", session_id="s-1", intent_revision=2
    )
    assert result.command.command_id == 4
    assert result.command.request_id == "request-x"
    assert result.duplicate is False
    body = json.loads(server.requests[-1].content)
    assert body == {"requestId": "request-x", "sessionId": "s-1", "intentRevision": 2}


def test_claim_duplicate_flag():
    server = FakeServer()
    record = command_page()["commands"][0]
    record["requestId"] = "request-x"
    server.on(
        "POST",
        "/commands/4/claim",
        httpx.Response(200, json={"command": record, "duplicate": True}),
    )
    assert client_for(server).claim_command(
        4, request_id="request-x", session_id="s-1", intent_revision=2
    ).duplicate is True


def test_ack_posts_protocol_body():
    server = FakeServer()
    server.on("POST", "/commands/4/ack", httpx.Response(200, json={"schemaVersion": "1"}))
    client_for(server).ack_command(4, Ack("s-1", 2, "request-x", "no_plan", "unsupported"))
    body = json.loads(server.requests[-1].content)
    assert body == {
        "sessionId": "s-1",
        "intentRevision": 2,
        "requestId": "request-x",
        "status": "no_plan",
        "detail": "unsupported",
    }


def test_submit_plan_new_202():
    server = FakeServer()
    server.on("POST", "/plans", httpx.Response(202, json={**plan_record(), "duplicate": False}))
    receipt = client_for(server).submit_plan(
        {
            "schemaVersion": "1",
            "sessionId": "s-1",
            "intentRevision": 2,
            "requestId": "request-x",
            "planId": "plan-x",
            "steps": [],
        }
    )
    assert receipt.status_code == 202 and receipt.kind == "new"
    assert receipt.plan.plan_id == "plan-x"


def test_submit_plan_duplicate_200():
    server = FakeServer()
    server.on(
        "POST",
        "/plans",
        httpx.Response(200, json={**plan_record(), "duplicate": True, "enforced": {"priority": 1}}),
    )
    receipt = client_for(server).submit_plan({"planId": "plan-x"})
    assert receipt.kind == "duplicate"
    assert receipt.enforced == {"priority": 1}


def test_submit_plan_accepts_the_plan_accept_envelope_wrapper():
    server = FakeServer()
    server.on(
        "POST",
        "/plans",
        httpx.Response(
            202,
            json={
                "plan": plan_record(status="accepted", revision=1),
                "duplicate": False,
                "enforced": {"priority": 1, "origin": "plan"},
            },
        ),
    )
    receipt = client_for(server).submit_plan({"planId": "plan-x"})
    assert receipt.plan.plan_id == "plan-x"
    assert receipt.plan.status == "accepted"
    assert receipt.enforced == {"priority": 1, "origin": "plan"}


def test_submit_plan_conflict_raises_conflict():
    server = FakeServer()
    server.on("POST", "/plans", httpx.Response(409, json={"error": "conflict"}))
    with pytest.raises(PlanConflictError) as info:
        client_for(server).submit_plan({"planId": "plan-x"})
    assert info.value.status == 409


def test_submit_plan_invalid_request_is_http_error():
    server = FakeServer()
    server.on("POST", "/plans", httpx.Response(400, json={"error": "invalid"}))
    with pytest.raises(BridgeHTTPError) as info:
        client_for(server).submit_plan({"planId": "plan-x"})
    assert info.value.status == 400


def test_get_plan_unknown_envelope():
    server = FakeServer()
    server.on(
        "GET",
        "/plans/plan-none",
        httpx.Response(
            200, json={"schemaVersion": "1", "planId": "plan-none", "status": "unknown", "revision": 0, "steps": []}
        ),
    )
    status = client_for(server).get_plan("plan-none")
    assert status.unknown and status.steps == []


def test_get_plan_malformed_record_is_a_protocol_error():
    server = FakeServer()
    server.on("GET", "/plans/plan-bad", httpx.Response(200, json={"planId": "plan-bad"}))
    with pytest.raises(BridgeProtocolError):
        client_for(server).get_plan("plan-bad")


def test_say_posts_stable_message_id():
    server = FakeServer()
    server.on("POST", "/say", httpx.Response(200, json={"schemaVersion": "1"}))
    client_for(server).say(
        "完成了", message_id="request-x-done", session_id="s-1", intent_revision=2
    )
    body = json.loads(server.requests[-1].content)
    assert body == {
        "text": "完成了",
        "messageId": "request-x-done",
        "sessionId": "s-1",
        "intentRevision": 2,
    }


def test_task_compat_endpoints():
    server = FakeServer()
    server.on("POST", "/task", httpx.Response(202, json={"schemaVersion": "1", "taskId": "t"}))
    server.on("GET", "/tasks/t", httpx.Response(202, json={"state": "in_flight", "taskId": "t"}))
    client = client_for(server)
    assert client.post_task({"taskId": "t"})["_status"] == 202
    assert client.get_task("t").status_code == 202


def test_events_and_control_endpoints():
    server = FakeServer()
    server.on("GET", "/events", httpx.Response(200, json={"events": [], "nextCursor": 9, "gap": False}))
    server.on("POST", "/cancel", httpx.Response(200, json={"ok": True}))
    server.on("POST", "/fault/clear", httpx.Response(200, json={"ok": True}))
    client = client_for(server)
    assert client.events(after=8)["nextCursor"] == 9
    assert client.cancel({"planId": "p"})["ok"] is True
    assert client.clear_fault("done")["ok"] is True
    assert json.loads(server.requests[-1].content) == {"reason": "done"}


def test_unreachable_bridge_reports_base_url_without_credentials():
    def handler(request):
        raise httpx.ConnectError("refused")

    client = BridgeClient("http://127.0.0.1:9", transport=httpx.MockTransport(handler))
    with pytest.raises(BridgeUnavailable) as info:
        client.health()
    assert "127.0.0.1:9" in str(info.value)


def test_timeout_is_reported_as_unavailable():
    def handler(request):
        raise httpx.ReadTimeout("slow")

    client = BridgeClient("http://bridge.test", transport=httpx.MockTransport(handler))
    with pytest.raises(BridgeUnavailable):
        client.health()


def test_invalid_json_body_is_a_protocol_error():
    server = FakeServer()
    server.on("GET", "/health", httpx.Response(200, text="not json"))
    with pytest.raises(BridgeProtocolError):
        client_for(server).health()


def test_redirects_are_not_followed():
    server = FakeServer()
    server.on(
        "GET",
        "/health",
        httpx.Response(302, headers={"Location": "http://elsewhere.test/health"}),
    )
    with pytest.raises(BridgeHTTPError) as info:
        client_for(server).health()
    assert info.value.status == 302
    assert len(server.requests) == 1


def test_close_releases_client():
    client = BridgeClient(
        "http://bridge.test",
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=health_body())),
    )
    client.health()
    client.close()
    assert client._client is None
