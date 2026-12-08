"""Loopback HTTP client for the mc-companion bridge (protocol v1).

Only loopback JSON is spoken here.  Every call has a timeout, redirects are
disabled (a redirect is a configuration error, not something to follow), and
failures are classified into a small set of exceptions so the coordinator can
tell "bridge is down" (retry/exit) apart from "the bridge rejected this plan"
(do not retry the same identity).

No credentials are involved; the client still never logs request bodies that
could contain host chat.  ``BridgeUnavailable`` reports only the base URL and
the exception class.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import httpx

from ..protocol import (
    Ack,
    Command,
    CommandPage,
    PlanReceipt,
    PlanStatus,
    ProtocolError,
)

DEFAULT_TIMEOUT_S = 5.0
MAX_WAIT_MS = 1000
REQUIRED_CAPABILITIES = ("plans", "command-claims")


class BridgeError(RuntimeError):
    """Base class for bridge failures."""


class BridgeUnavailable(BridgeError):
    """The bridge could not be reached within the timeout."""


class BridgeHTTPError(BridgeError):
    """The bridge returned a non-success status."""

    def __init__(self, status: int, message: str, payload: Any = None) -> None:
        super().__init__(f"bridge HTTP {status}: {message}")
        self.status = status
        self.payload = payload


class PlanConflictError(BridgeHTTPError):
    """``POST /plans`` returned 409: identity or content conflict."""


class BridgeProtocolError(BridgeError):
    """The bridge returned something that does not match the v1 contract."""


@dataclass
class HealthReport:
    ok: bool
    schema_version: str
    capabilities: set[str]
    session_id: str | None
    state: str | None
    faults: list[Any] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    def missing_capabilities(self, required: Sequence[str] = REQUIRED_CAPABILITIES) -> list[str]:
        return [name for name in required if name not in self.capabilities]


@dataclass
class ClaimResult:
    command: Command
    duplicate: bool
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskQuery:
    status_code: int
    body: dict[str, Any]


def _capabilities(value: Any) -> set[str]:
    if isinstance(value, Mapping):
        return {str(key) for key, enabled in value.items() if enabled}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return {str(item) for item in value}
    return set()


class BridgeClient:
    """Synchronous JSON client; the coordinator calls it through a thread."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8765",
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty string")
        self.base_url = base_url.strip().rstrip("/")
        self.timeout_s = float(timeout_s)
        self._transport = transport
        self._client = client
        self._owns_client = client is None

    # -- plumbing -----------------------------------------------------------
    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                base_url=self.base_url,
                timeout=httpx.Timeout(self.timeout_s),
                transport=self._transport,
                follow_redirects=False,
                trust_env=False,
            )
        return self._client

    def close(self) -> None:
        if self._client is not None and self._owns_client:
            self._client.close()
        self._client = None

    def __enter__(self) -> "BridgeClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Mapping[str, Any] | None = None,
        timeout_s: float | None = None,
        allow_status: Sequence[int] = (),
    ) -> tuple[int, dict[str, Any]]:
        try:
            response = self._http().request(
                method,
                path,
                params=params,
                json=json_body,
                timeout=timeout_s if timeout_s is not None else self.timeout_s,
            )
        except httpx.TimeoutException as exc:
            raise BridgeUnavailable(
                f"bridge timeout at {self.base_url} ({exc.__class__.__name__})"
            ) from exc
        except httpx.TransportError as exc:
            # Reset owned HTTP pool on transport/connect errors so sleep/wake or
            # executor restarts recover cleanly on the next poll instead of reusing
            # dead sockets indefinitely.
            if self._owns_client:
                try:
                    self.close()
                except Exception:
                    self._client = None
            raise BridgeUnavailable(
                f"bridge unreachable at {self.base_url} ({exc.__class__.__name__})"
            ) from exc
        status = response.status_code
        payload: Any = None
        text = response.text
        if text:
            try:
                payload = response.json()
            except ValueError:
                payload = None
        if status >= 400 and status not in allow_status:
            message = ""
            if isinstance(payload, Mapping):
                message = str(payload.get("error") or payload.get("message") or "")
            raise BridgeHTTPError(status, message or text[:200], payload)
        if not (200 <= status < 300 or status in allow_status):
            raise BridgeHTTPError(status, text[:200], payload)
        if not isinstance(payload, Mapping):
            raise BridgeProtocolError(
                f"{method} {path} returned a non-object JSON body"
            )
        return status, dict(payload)

    # -- health / state -----------------------------------------------------
    def health(self) -> HealthReport:
        _, body = self._request("GET", "/health")
        schema_version = body.get("schemaVersion")
        if schema_version != "1":
            raise BridgeProtocolError(
                f"bridge schemaVersion is {schema_version!r}, expected '1'"
            )
        session_id = body.get("sessionId")
        state = body.get("state")
        faults = body.get("faults")
        return HealthReport(
            ok=bool(body.get("ok")),
            schema_version=str(schema_version),
            capabilities=_capabilities(body.get("capabilities")),
            session_id=session_id if isinstance(session_id, str) else None,
            state=state if isinstance(state, str) else None,
            faults=list(faults) if isinstance(faults, list) else [],
            raw=body,
        )

    def state(self) -> dict[str, Any]:
        _, body = self._request("GET", "/state")
        return body

    def observation(self) -> dict[str, Any]:
        _, body = self._request("GET", "/observation")
        return body

    def skills(self, all: bool = True) -> dict[str, Any]:
        _, body = self._request("GET", "/skills", params={"all": 1} if all else None)
        return body

    def candidates(self) -> dict[str, Any]:
        _, body = self._request("GET", "/candidates")
        return body

    def post_candidates(self, bindings: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        _, body = self._request("POST", "/candidates", json_body={"bindings": dict(bindings)})
        return body

    def craft_check(self, item: str, count: int = 1) -> dict[str, Any] | None:
        """Read-only check of live 1.21.6 recipe & material shortages; returns None if unsupported."""
        if not isinstance(item, str) or not item.strip():
            return None
        try:
            status, body = self._request(
                "GET",
                "/craft-check",
                params={"item": item.strip(), "count": max(1, int(count))},
                allow_status=(400, 404),
            )
        except BridgeError:
            return None
        return body if status == 200 else None

    # -- commands -----------------------------------------------------------
    def commands(
        self, after: int = 0, wait_ms: int = 0, pending: bool = False
    ) -> CommandPage:
        if not isinstance(after, int) or isinstance(after, bool) or after < 0:
            raise ValueError("after must be a safe non-negative integer")
        wait = max(0, min(MAX_WAIT_MS, int(wait_ms)))
        params: dict[str, Any] = {"after": after, "waitMs": wait}
        if pending:
            params["pending"] = 1
        timeout = max(self.timeout_s, wait / 1000.0 + 1.5)
        _, body = self._request("GET", "/commands", params=params, timeout_s=timeout)
        try:
            return CommandPage.from_wire(body)
        except ProtocolError as exc:
            raise BridgeProtocolError(f"invalid command page: {exc}") from exc

    def claim_command(
        self,
        command_id: int,
        *,
        request_id: str,
        session_id: str,
        intent_revision: int,
    ) -> ClaimResult:
        _, body = self._request(
            "POST",
            f"/commands/{int(command_id)}/claim",
            json_body={
                "requestId": request_id,
                "sessionId": session_id,
                "intentRevision": intent_revision,
            },
        )
        record = body.get("command") if isinstance(body.get("command"), Mapping) else body
        try:
            command = Command.from_wire(
                record,
                page_session_id=session_id,
                page_intent_revision=intent_revision,
            )
        except ProtocolError as exc:
            raise BridgeProtocolError(f"invalid claim response: {exc}") from exc
        return ClaimResult(command=command, duplicate=bool(body.get("duplicate")), raw=body)

    def ack_command(self, command_id: int, ack: Ack) -> dict[str, Any]:
        _, body = self._request(
            "POST", f"/commands/{int(command_id)}/ack", json_body=ack.to_wire()
        )
        return body

    # -- plans --------------------------------------------------------------
    def submit_plan(self, payload: Mapping[str, Any]) -> PlanReceipt:
        status, body = self._request(
            "POST", "/plans", json_body=payload, allow_status=(409,)
        )
        if status == 409:
            raise PlanConflictError(
                409, "plan identity or content conflict", payload=body
            )
        receipt = PlanReceipt.from_response(status, body)
        if receipt.plan is None:
            raise BridgeProtocolError("plan receipt lacks a plan record")
        return receipt

    def get_plan(self, plan_id: str) -> PlanStatus:
        _, body = self._request("GET", f"/plans/{plan_id}")
        try:
            return PlanStatus.from_wire(body)
        except ProtocolError as exc:
            raise BridgeProtocolError(f"invalid plan record: {exc}") from exc

    # -- compatibility single-task entry -----------------------------------
    def post_task(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        status, body = self._request("POST", "/task", json_body=payload, allow_status=(200, 202))
        body = dict(body)
        body.setdefault("_status", status)
        return body

    def get_task(self, task_id: str) -> TaskQuery:
        status, body = self._request(
            "GET", f"/tasks/{task_id}", allow_status=(200, 202, 404, 410)
        )
        return TaskQuery(status_code=status, body=body)

    def events(self, after: int = 0) -> dict[str, Any]:
        _, body = self._request("GET", "/events", params={"after": int(after)})
        return body

    # -- companion signals & proactive (Priority 4) -------------------------
    def signals(self, after: int = 0, limit: int = 50) -> dict[str, Any]:
        _, body = self._request(
            "GET", "/signals", params={"after": int(after), "limit": int(limit)}
        )
        return body

    def submit_proactive(
        self,
        *,
        task_id: str,
        skill_id: str,
        params: Mapping[str, Any] | None = None,
        timeout_ms: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schemaVersion": "1",
            "taskId": task_id,
            "skillId": skill_id,
            "params": dict(params or {}),
        }
        if timeout_ms is not None:
            payload["timeoutMs"] = int(timeout_ms)
        status, body = self._request(
            "POST", "/proactive", json_body=payload, allow_status=(200, 202, 409)
        )
        out = dict(body)
        out.setdefault("_status", status)
        return out

    # -- control ------------------------------------------------------------
    def cancel(self, request: Mapping[str, Any]) -> dict[str, Any]:
        _, body = self._request("POST", "/cancel", json_body=dict(request))
        return body

    def clear_fault(self, reason: str = "") -> dict[str, Any]:
        _, body = self._request("POST", "/fault/clear", json_body={"reason": reason})
        return body

    def say(
        self,
        text: str,
        *,
        message_id: str,
        session_id: str | None = None,
        intent_revision: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"text": text, "messageId": message_id}
        if session_id is not None:
            payload["sessionId"] = session_id
        if intent_revision is not None:
            payload["intentRevision"] = intent_revision
        _, body = self._request("POST", "/say", json_body=payload)
        return body


__all__ = [
    "BridgeClient",
    "BridgeError",
    "BridgeUnavailable",
    "BridgeHTTPError",
    "BridgeProtocolError",
    "PlanConflictError",
    "HealthReport",
    "ClaimResult",
    "TaskQuery",
    "REQUIRED_CAPABILITIES",
]
