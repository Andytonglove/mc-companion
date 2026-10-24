"""Protocol tests: identities, wire parsing, schema/cases agreement."""

from __future__ import annotations

import hashlib
import json

import pytest

from mc_planner import protocol as P
from mc_planner.protocol import (
    Ack,
    Command,
    CommandPage,
    DuplicateKeyError,
    Identity,
    NonFiniteNumberError,
    OutboxEntry,
    PlanReceipt,
    PlanRequest,
    PlanStatus,
    PlanStep,
    ProtocolError,
    deadline_for,
    digest_for,
    identity_for,
    loads_strict,
    task_id_for,
    validate_plan_request,
    validate_plan_status,
    validate_skill_params,
)


# ---------------------------------------------------------------------------
# Stable identities and deadline
# ---------------------------------------------------------------------------


def test_digest_is_sha256_prefix_of_session_command_revision():
    expected = hashlib.sha256(b"s-fake:42:7").hexdigest()[:24]
    assert digest_for("s-fake", 42, 7) == expected
    assert len(digest_for("s-fake", 42, 7)) == 24


@pytest.mark.parametrize(
    "session,command,revision",
    [
        ("s-1", 1, 1),
        ("s-2", 1, 1),
        ("s-1", 2, 1),
        ("s-1", 1, 2),
    ],
)
def test_digest_changes_with_each_identity_component(session, command, revision):
    assert digest_for(session, command, revision) == hashlib.sha256(
        f"{session}:{command}:{revision}".encode()
    ).hexdigest()[:24]


def test_identity_layout_is_stable():
    identity = identity_for("s-example", 42, 7)
    assert identity.request_id == "request-" + identity.digest
    assert identity.plan_id == "plan-" + identity.digest
    assert identity.task_id(0) == identity.plan_id + "-s0"
    assert identity.task_id(3) == identity.plan_id + "-s3"
    assert identity_for("s-example", 42, 7) == identity


def test_identity_rejects_invalid_components():
    with pytest.raises(ProtocolError):
        identity_for("", 1, 1)
    with pytest.raises(ProtocolError):
        identity_for("s", -1, 1)
    with pytest.raises(ProtocolError):
        identity_for("s", 1, -1)
    with pytest.raises(ProtocolError):
        identity_for("s", True, 1)


def test_task_id_for_validates_index():
    assert task_id_for("plan-x", 0) == "plan-x-s0"
    with pytest.raises(ProtocolError):
        task_id_for("plan-x", -1)


def test_deadline_is_command_time_plus_timeout_and_does_not_move():
    at_ms = 1_900_000_000_000
    first = deadline_for(at_ms, 10)
    second = deadline_for(at_ms, 10)
    assert first == second == at_ms / 1000.0 + 10.0
    assert deadline_for(at_ms, 0.5) == at_ms / 1000.0 + 0.5


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_deadline_rejects_invalid_timeout(timeout):
    with pytest.raises(ProtocolError):
        deadline_for(1_700_000_000_000, timeout)


# ---------------------------------------------------------------------------
# Strict JSON
# ---------------------------------------------------------------------------


def test_loads_strict_accepts_normal_json():
    assert loads_strict('{"a": 1, "b": [true, null]}') == {"a": 1, "b": [True, None]}


def test_loads_strict_rejects_duplicate_keys():
    with pytest.raises(DuplicateKeyError):
        loads_strict('{"a": 1, "a": 2}')


def test_loads_strict_rejects_nested_duplicate_keys():
    with pytest.raises(DuplicateKeyError):
        loads_strict('{"outer": {"x": 1, "x": 2}}')


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_loads_strict_rejects_non_finite_constants(constant):
    with pytest.raises(NonFiniteNumberError):
        loads_strict('{"value": %s}' % constant)


def test_loads_strict_rejects_overflow_to_infinity():
    with pytest.raises(NonFiniteNumberError):
        loads_strict('{"value": 1e999}')


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def test_command_from_executor_record():
    command = Command.from_wire(
        {
            "id": 9,
            "kind": "control",
            "text": "采集4个橡木原木",
            "from": "Player",
            "sessionId": "s-9",
            "intentRevision": 3,
            "createdAt": 1_700_000_000_000,
            "status": "pending",
        }
    )
    assert command.command_id == 9
    assert command.kind == "control"
    assert command.at_ms == 1_700_000_000_000
    assert command.can_authorise_plan
    assert not command.read_only
    assert not command.claimed


def test_command_accepts_commandid_and_at_aliases():
    command = Command.from_wire(
        {"commandId": 4, "at": 1234, "text": "x"},
        page_session_id="s-page",
        page_intent_revision=5,
    )
    assert command.command_id == 4
    assert command.session_id == "s-page"
    assert command.intent_revision == 5
    assert command.at_ms == 1234


def test_command_chat_and_query_are_read_only():
    chat = Command.from_wire(
        {"id": 1, "kind": "chat", "text": "你好", "sessionId": "s", "intentRevision": 1, "createdAt": 1}
    )
    query = Command.from_wire(
        {"id": 2, "kind": "query", "text": "背包", "sessionId": "s", "intentRevision": 1, "createdAt": 1}
    )
    assert chat.read_only and not chat.can_authorise_plan
    assert query.read_only and not query.can_authorise_plan


def test_command_rule_handled_detection():
    command = Command.from_wire(
        {
            "id": 1,
            "kind": "control",
            "text": "过来",
            "sessionId": "s",
            "intentRevision": 1,
            "createdAt": 1,
            "handledByRule": True,
        }
    )
    assert command.handled_by_rule
    assert command.request_id is None


def test_command_rejects_missing_identity():
    with pytest.raises(ProtocolError):
        Command.from_wire({"id": 1, "kind": "control", "text": "x", "sessionId": "s", "createdAt": 1})
    with pytest.raises(ProtocolError):
        Command.from_wire({"id": 1, "kind": "control", "text": "x", "intentRevision": 1, "createdAt": 1})
    with pytest.raises(ProtocolError):
        Command.from_wire(
            {"id": 1, "kind": "control", "text": "x", "sessionId": "s", "intentRevision": 1}
        )


def test_command_rejects_unknown_kind():
    with pytest.raises(ProtocolError):
        Command.from_wire(
            {"id": 1, "kind": "dance", "text": "x", "sessionId": "s", "intentRevision": 1, "createdAt": 1}
        )


def test_command_page_cursor_and_gap():
    page = CommandPage.from_wire(
        {
            "schemaVersion": "1",
            "sessionId": "s",
            "intentRevision": 2,
            "commands": [
                {"id": 5, "kind": "control", "text": "a", "createdAt": 10},
                {"id": 6, "kind": "chat", "text": "b", "createdAt": 11},
            ],
            "nextCursor": 7,
            "gap": True,
        }
    )
    assert page.next_cursor == 7
    assert page.gap is True
    assert [command.command_id for command in page.commands] == [5, 6]
    assert page.session_id == "s"
    assert page.intent_revision == 2


def test_command_page_falls_back_to_max_id_cursor():
    page = CommandPage.from_wire(
        {
            "schemaVersion": "1",
            "sessionId": "s",
            "intentRevision": 1,
            "commands": [{"id": 3, "kind": "control", "text": "a", "createdAt": 1}],
        }
    )
    assert page.next_cursor == 4


def test_command_page_rejects_missing_session_or_revision():
    with pytest.raises(ProtocolError):
        CommandPage.from_wire({"intentRevision": 1, "commands": []})
    with pytest.raises(ProtocolError):
        CommandPage.from_wire({"sessionId": "s", "commands": []})


# ---------------------------------------------------------------------------
# Plan request / status records
# ---------------------------------------------------------------------------


def test_plan_request_roundtrip():
    request = PlanRequest(
        session_id="s",
        intent_revision=2,
        request_id="request-x",
        plan_id="plan-x",
        steps=[PlanStep("plan-x-s0", "inventory", {}, reason="查背包")],
        command_id=1,
        expires_at=1900000000000,
    )
    payload = request.to_wire()
    assert list(payload)[:6] == [
        "schemaVersion",
        "sessionId",
        "intentRevision",
        "commandId",
        "requestId",
        "planId",
    ]
    assert payload["steps"] == [
        {"taskId": "plan-x-s0", "skillId": "inventory", "params": {}, "reason": "查背包"}
    ]
    parsed = PlanRequest.from_wire(payload)
    assert parsed.plan_id == "plan-x"
    assert parsed.steps[0].skill_id == "inventory"


def test_plan_request_serialises_recovery_pair():
    request = PlanRequest(
        session_id="s",
        intent_revision=2,
        request_id="request-x",
        plan_id="plan-x",
        steps=[PlanStep("plan-x-s0", "collect_blocks", {"block": "oak_log"})],
        root_failure_id="task-old",
        recovery_attempt=1,
    )
    payload = request.to_wire()
    assert payload["rootFailureId"] == "task-old"
    assert payload["recoveryAttempt"] == 1


def test_plan_status_unknown_envelope():
    status = PlanStatus.from_wire(
        {"schemaVersion": "1", "planId": "plan-x", "status": "unknown", "revision": 0, "steps": []}
    )
    assert status.unknown and status.terminal
    assert status.steps == [] and status.revision == 0


def test_plan_status_parses_result_data():
    status = PlanStatus.from_wire(
        {
            "schemaVersion": "1",
            "planId": "plan-x",
            "status": "done",
            "revision": 2,
            "steps": [
                {
                    "taskId": "plan-x-s0",
                    "skillId": "give_item",
                    "params": {"item": "oak_planks"},
                    "status": "success",
                    "result": {
                        "taskId": "plan-x-s0",
                        "skillId": "give_item",
                        "status": "success",
                        "durationMs": 5,
                        "data": {"kind": "delivered", "deliveredCount": 3},
                    },
                }
            ],
        }
    )
    assert status.success
    assert status.steps[0].result.data["deliveredCount"] == 3
    assert status.steps[0].result.success


def test_plan_status_accepts_plan_wrapper():
    status = PlanStatus.from_wire(
        {
            "plan": {
                "schemaVersion": "1",
                "planId": "plan-y",
                "status": "accepted",
                "revision": 1,
                "steps": [],
            },
            "duplicate": False,
        }
    )
    assert status.plan_id == "plan-y"
    assert status.accepted_or_running


def test_plan_status_rejects_bad_vocabulary():
    with pytest.raises(ProtocolError):
        PlanStatus.from_wire({"planId": "p", "status": "finished", "revision": 0, "steps": []})
    with pytest.raises(ProtocolError):
        PlanStatus.from_wire(
            {
                "planId": "p",
                "status": "running",
                "revision": 1,
                "steps": [{"taskId": "t", "skillId": "inventory", "params": {}, "status": "queued"}],
            }
        )
    with pytest.raises(ProtocolError):
        PlanStatus.from_wire(
            {
                "planId": "p",
                "status": "done",
                "revision": 2,
                "steps": [
                    {
                        "taskId": "t",
                        "skillId": "inventory",
                        "params": {},
                        "status": "success",
                        "result": {"taskId": "t", "skillId": "inventory", "status": "success"},
                    }
                ],
            }
        )


def test_plan_receipt_classification():
    body = {
        "schemaVersion": "1",
        "planId": "plan-x",
        "status": "accepted",
        "revision": 1,
        "steps": [],
    }
    assert PlanReceipt.from_response(202, {**body, "duplicate": False}).kind == "new"
    assert PlanReceipt.from_response(200, {**body, "duplicate": True}).kind == "duplicate"
    assert PlanReceipt.from_response(409, {"error": "conflict"}).kind == "rejected"


def test_ack_validates_status_and_truncates_detail():
    ack = Ack("s", 1, "request-x", "failed", "x" * 2000)
    assert ack.status == "failed"
    assert len(ack.to_wire()["detail"]) == 1000
    with pytest.raises(ProtocolError):
        Ack("s", 1, "request-x", "maybe")


def test_outbox_entry_roundtrip():
    entry = OutboxEntry(
        message_id="request-x-done",
        text="完成了",
        session_id="s",
        intent_revision=2,
        command_id=3,
    )
    restored = OutboxEntry.from_state(entry.to_state())
    assert restored == entry
    assert entry.to_wire()["messageId"] == "request-x-done"


# ---------------------------------------------------------------------------
# Shared cases agreement (schemas/bridge/v1/cases.json)
# ---------------------------------------------------------------------------


def test_valid_plan_request_cases_pass_both_backends(cases):
    for case in cases["planRequest"]["valid"]:
        payload = case["payload"]
        assert validate_plan_request(payload) == [], case["name"]
        assert validate_plan_request(payload, use_jsonschema=False) == [], case["name"]


def test_invalid_plan_request_cases_are_rejected_by_both_backends(cases):
    for case in cases["planRequest"]["invalid"]:
        payload = case["payload"]
        assert validate_plan_request(payload), f"{case['name']} accepted by jsonschema"
        assert validate_plan_request(payload, use_jsonschema=False), (
            f"{case['name']} accepted by fail-closed subset"
        )


def test_valid_plan_status_cases_pass_both_backends(cases):
    for case in cases["planStatus"]["valid"]:
        payload = case["payload"]
        assert validate_plan_status(payload) == [], case["name"]
        assert validate_plan_status(payload, use_jsonschema=False) == [], case["name"]


def test_invalid_plan_status_cases_are_rejected_by_both_backends(cases):
    for case in cases["planStatus"]["invalid"]:
        payload = case["payload"]
        assert validate_plan_status(payload), case["name"]
        assert validate_plan_status(payload, use_jsonschema=False), case["name"]


def test_schema_contract_guard_rejects_unsafe_schema_shapes():
    guard = P._schema_contract_issues
    assert guard({"type": "object", "customKeyword": 1})
    assert guard({"type": "string", "format": "email"})
    assert guard({"$ref": "https://example.test/external.json"})
    assert guard({"type": "object", "properties": {"x": {"type": "string"}}}) == []


def test_shared_schema_exists_and_has_no_unsupported_contract_issues():
    assert P.validation_backend() in ("jsonschema", "subset")
    assert P.schema_issues("plan-request.schema.json") == []
    assert P.schema_issues("plan-status.schema.json") == []


def test_semantic_follow_rule_is_independent_of_schema(cases):
    case = next(
        item
        for item in cases["planRequest"]["invalid"]
        if item["name"] == "non_last_follow_without_duration"
    )
    payload = case["payload"]
    # Schema alone accepts it; the semantic layer must reject the whole plan.
    assert P._fallback_plan_request_errors(payload) == []
    assert P.validate_plan_semantics(payload)


# ---------------------------------------------------------------------------
# Skill parameters (Python mirror of Node paramsSchema)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "skill,params",
    [
        ("collect_blocks", {"block": "oak_log", "count": 2, "radius": 32}),
        ("craft_item", {"item": "wooden_pickaxe", "count": 1}),
        ("equip_item", {"item": "iron_helmet", "slot": "head"}),
        ("equip_item", {"mode": "best_armor"}),
        ("give_item", {"item": "oak_planks", "all": True}),
        ("place_block", {"block": "crafting_table", "near": "bot", "distance": 4}),
        ("attack_mob", {"target": "zombie", "count": 3}),
        ("follow", {"distance": 3, "durationMs": 5000}),
        ("build_shelter", {"blueprint": "hut_5x5", "material": "cobblestone"}),
    ],
)
def test_skill_params_accept_valid(skill, params):
    assert validate_skill_params(skill, params) == []


@pytest.mark.parametrize(
    "skill,params,needle",
    [
        ("collect_blocks", {"block": "oak_log", "count": "many"}, "integer"),
        ("collect_blocks", {"block": "oak_log", "count": 300}, "<= 256"),
        ("collect_blocks", {"count": 1}, "block"),
        ("collect_blocks", {"block": "oak_log", "bogus": 1}, "bogus"),
        ("place_block", {"block": "stone"}, "crafting_table"),
        ("attack_mob", {"target": "enderman"}, "whitelisted"),
        ("craft_item", {"item": "golden_sword"}, "whitelist"),
        ("give_item", {"item": "oak_planks", "all": True, "count": 2}, "cannot be combined"),
        ("equip_item", {"item": "iron_helmet", "mode": "best_armor"}, "exactly one"),
        ("equip_item", {}, "exactly one"),
        ("build_shelter", {"blueprint": "castle_9x9"}, "one of"),
        ("inventory", {"item": "minecraft:oak_log"}, "bare item id"),
        ("mine_blocks", {"block": "stone", "count": 1.5}, "integer"),
    ],
)
def test_skill_params_reject_invalid(skill, params, needle):
    errors = " ".join(validate_skill_params(skill, params))
    assert needle in errors, errors


def test_skill_params_rejects_non_object():
    assert validate_skill_params("inventory", []) == ["params must be a JSON object"]


def test_validate_plan_request_does_not_fill_defaults(cases):
    payload = cases["planRequest"]["valid"][0]["payload"]
    steps_before = json.loads(json.dumps(payload["steps"]))
    validate_plan_request(payload)
    assert payload["steps"] == steps_before
    assert "count" not in payload["steps"][0]["params"]


def test_shared_cases_count_is_stable(cases):
    assert len(cases["planRequest"]["valid"]) == 6
    assert len(cases["planRequest"]["invalid"]) == 17
    assert len(cases["planStatus"]["valid"]) == 3
    assert len(cases["planStatus"]["invalid"]) == 3
