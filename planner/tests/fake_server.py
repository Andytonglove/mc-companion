"""A real localhost HTTP fake bridge for daemon/end-to-end tests (no game)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Mapping, Sequence
from urllib.parse import parse_qs, urlsplit

from mc_planner.protocol import PlanStatus

from helpers import make_command, make_observation, skills_payload, success_steps


class FakeBridgeState:
    def __init__(
        self,
        *,
        session_id: str = "s-http",
        intent_revision: int = 1,
        commands: Sequence[Mapping[str, Any]] | None = None,
        plan_status: str = "done",
    ) -> None:
        self.session_id = session_id
        self.intent_revision = intent_revision
        self.commands = [dict(command) for command in (commands or [])]
        self.plan_status = plan_status
        self.plans: dict[str, dict[str, Any]] = {}
        self.plans_received: list[dict[str, Any]] = []
        self.acks: list[dict[str, Any]] = []
        self.said: list[dict[str, Any]] = []
        self.cancel_requests: list[dict[str, Any]] = []
        self.requests: list[tuple[str, str]] = []
        self.lock = threading.Lock()

    # -- plan helpers -------------------------------------------------------
    def _plan_doc(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if self.plan_status == "done":
            steps = success_steps(payload)
        elif self.plan_status in ("accepted", "running"):
            steps = [
                {
                    "taskId": step["taskId"],
                    "skillId": step["skillId"],
                    "params": step["params"],
                    "status": "pending",
                }
                for step in payload["steps"]
            ]
        else:
            steps = []
        return {
            "schemaVersion": "1",
            "planId": payload["planId"],
            "sessionId": payload["sessionId"],
            "intentRevision": payload["intentRevision"],
            "requestId": payload["requestId"],
            "commandId": payload.get("commandId"),
            "priority": 1,
            "status": self.plan_status,
            "acceptedAt": 1_700_000_000_000,
            "updatedAt": 1_700_000_000_100,
            "revision": 1,
            "steps": steps,
        }

    # -- routing ------------------------------------------------------------
    def handle(self, method: str, path: str, query: Mapping[str, list[str]], body: Any):
        self.requests.append((method, path))
        parts = [part for part in path.split("/") if part]
        if method == "GET" and path == "/health":
            return 200, {
                "ok": True,
                "schemaVersion": "1",
                "capabilities": {"plans": True, "command-claims": True},
                "sessionId": self.session_id,
                "state": "idle",
                "faults": [],
            }
        if method == "GET" and path == "/state":
            return 200, {
                "sessionId": self.session_id,
                "intentRevision": self.intent_revision,
                "state": "idle",
                "faults": [],
                "current": None,
            }
        if method == "GET" and path == "/observation":
            return 200, make_observation(sessionId=self.session_id)
        if method == "GET" and path == "/skills":
            return 200, skills_payload()
        if method == "GET" and path == "/candidates":
            return 200, {"schemaVersion": "1", "candidates": [], "diagnoses": []}
        if method == "GET" and path == "/commands":
            after = int((query.get("after") or ["0"])[0])
            pending = bool(int((query.get("pending") or ["0"])[0]))
            selected = [command for command in self.commands if int(command["id"]) >= after]
            if pending:
                selected = [
                    command
                    for command in selected
                    if command.get("status", "pending") == "pending"
                ]
            next_cursor = max([after] + [int(command["id"]) + 1 for command in selected])
            return 200, {
                "schemaVersion": "1",
                "sessionId": self.session_id,
                "intentRevision": self.intent_revision,
                "commands": [dict(command) for command in selected],
                "nextCursor": next_cursor,
                "gap": False,
            }
        if method == "POST" and len(parts) == 3 and parts[0] == "commands":
            command_id = int(parts[1])
            for command in self.commands:
                if int(command["id"]) != command_id:
                    continue
                if parts[2] == "claim":
                    request_id = str(body.get("requestId"))
                    existing = command.get("requestId")
                    if existing is not None and existing != request_id:
                        return 409, {"error": "command already claimed"}
                    duplicate = existing == request_id
                    command["requestId"] = request_id
                    command["status"] = "claimed"
                    record = dict(command)
                    return 200, {
                        "schemaVersion": "1",
                        "id": command_id,
                        **record,
                        "command": record,
                        "duplicate": duplicate,
                    }
                if parts[2] == "ack":
                    self.acks.append({"commandId": command_id, **body})
                    return 200, {"schemaVersion": "1", **command, "command": dict(command)}
            return 404, {"error": "unknown command"}
        if method == "POST" and path == "/plans":
            payload = dict(body)
            self.plans_received.append(payload)
            plan_id = payload["planId"]
            if plan_id in self.plans:
                return 200, {**self._plan_doc(payload), "duplicate": True}
            self.plans[plan_id] = payload
            return 202, {**self._plan_doc(payload), "duplicate": False}
        if method == "GET" and len(parts) == 2 and parts[0] == "plans":
            plan_id = parts[1]
            if plan_id not in self.plans:
                return 200, {
                    "schemaVersion": "1",
                    "planId": plan_id,
                    "status": "unknown",
                    "revision": 0,
                    "steps": [],
                }
            return 200, self._plan_doc(self.plans[plan_id])
        if method == "POST" and path == "/say":
            message_id = body.get("messageId")
            for entry in self.said:
                if entry["messageId"] == message_id:
                    if entry["text"] != body.get("text"):
                        return 409, {"error": "messageId conflict"}
                    return 200, {"schemaVersion": "1", "duplicate": True}
            self.said.append(
                {
                    "text": body.get("text"),
                    "messageId": message_id,
                    "sessionId": body.get("sessionId"),
                    "intentRevision": body.get("intentRevision"),
                }
            )
            return 200, {"schemaVersion": "1"}
        if method == "POST" and path == "/cancel":
            self.cancel_requests.append(dict(body))
            return 200, {"ok": True}
        if method == "POST" and path == "/fault/clear":
            return 200, {"ok": True}
        if method == "POST" and path == "/task":
            return 202, {"schemaVersion": "1", "taskId": body.get("taskId")}
        return 404, {"error": "unknown route"}


class FakeBridgeServer:
    def __init__(self, state: FakeBridgeState | None = None, **kwargs) -> None:
        self.state = state or FakeBridgeState(**kwargs)
        app = self.state

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):  # keep test output clean
                pass

            def _dispatch(self, method: str) -> None:
                parsed = urlsplit(self.path)
                query = parse_qs(parsed.query)
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                body: Any = {}
                if raw:
                    try:
                        body = json.loads(raw)
                    except ValueError:
                        body = {}
                with app.lock:
                    status, payload = app.handle(method, parsed.path, query, body)
                data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._dispatch("GET")

            def do_POST(self):
                self._dispatch("POST")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}"

    def __enter__(self) -> "FakeBridgeServer":
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)


def make_server(*, plan_status="done", commands=None, **kwargs) -> FakeBridgeServer:
    if commands is None:
        commands = [make_command(1, text="采集4个橡木原木")]
    state = FakeBridgeState(commands=commands, plan_status=plan_status, **kwargs)
    # Commands are appended by the bridge for the *current* session; make the
    # fixture consistent so outbox bindings are not considered stale.
    for command in state.commands:
        command["sessionId"] = state.session_id
        command["intentRevision"] = state.intent_revision
    return FakeBridgeServer(state)
