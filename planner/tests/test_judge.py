"""Judge configuration, adapters, distribution validation and auto policy."""

from __future__ import annotations

import json

import httpx
import pytest

from mc_planner.arbiter.budget import BudgetLedger, PriceTable
from mc_planner.arbiter.candidates import CandidateSet, parse_candidates
from mc_planner.arbiter.judge import (
    JudgeConfig,
    JudgeConfigError,
    JudgeResponseError,
    JudgeService,
    parse_generative_answer,
)
from mc_planner.jev_client import (
    TypedJudgeClient,
    TypedJudgeError,
    join_endpoint,
    temperature_scaled_score,
    validate_distribution,
)
from mc_planner.model_client import ModelClient

ENV_DRY = {
    "MC_JUDGE_BASE_URL": "",
    "MC_JUDGE_MODEL": "",
    "JEV_BASE_URL": "",
    "JEV_API_KEY": "",
}
ENV_PAIR = {
    "MC_JUDGE_BASE_URL": "https://judge.example/v1",
    "MC_JUDGE_MODEL": "judge-model",
    "MC_JUDGE_PROTOCOL": "openai",
    "MC_JUDGE_API_KEY": "judge-key",
    "MC_MODEL_TIMEOUT_S": "7",
    "JEV_BASE_URL": "https://jev.example",
    "JEV_ENDPOINT": "v1/other",
}
ENV_TYPED = {
    "MC_JUDGE_BASE_URL": "https://judge.example",
    "MC_JUDGE_MODEL": "judge-typed",
    "MC_JUDGE_PROTOCOL": "typed",
    "MC_JUDGE_ENDPOINT": "v2/systemone",
    "JEV_ENDPOINT": "v1/other",
}


def candidates() -> CandidateSet:
    return parse_candidates(
        {
            "candidates": [
                {"skillId": "follow", "params": {"distance": 3, "durationMs": 3000}},
                {"skillId": "collect_blocks", "params": {"block": "oak_log", "count": 4}},
            ]
        },
        high_risk_skills=("collect_blocks",),
    )


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_dry_run_config_when_nothing_is_configured():
    config = JudgeConfig.from_env(ENV_DRY)
    assert config.source == "dry"
    assert config.dry_run is True
    assert config.mode == "shadow"
    assert config.allow_auto is False
    assert config.auto_ready is False


def test_pair_wins_over_jev_and_uses_model_timeout():
    config = JudgeConfig.from_env(ENV_PAIR)
    assert config.source == "pair"
    assert config.protocol == "openai"
    assert config.base_url == "https://judge.example/v1"
    assert config.model == "judge-model"
    assert config.timeout_s == 7.0
    assert config.endpoint == "v1/other"  # MC_JUDGE_ENDPOINT absent -> JEV_ENDPOINT


def test_pair_endpoint_precedence():
    env = dict(ENV_PAIR, MC_JUDGE_ENDPOINT="v9/judge", JEV_ENDPOINT="v1/other")
    assert JudgeConfig.from_env(env).endpoint == "v9/judge"
    env["MC_JUDGE_ENDPOINT"] = ""
    assert JudgeConfig.from_env(env).endpoint == "v1/other"


def test_typed_protocol_pair():
    config = JudgeConfig.from_env(ENV_TYPED)
    assert config.protocol == "typed"
    assert config.endpoint == "v2/systemone"


def test_jev_fallback_uses_default_base_model_and_two_second_timeout():
    config = JudgeConfig.from_env({"JEV_BASE_URL": "https://jev.example"})
    assert config.source == "jev"
    assert config.protocol == "typed"
    assert config.base_url == "https://jev.example"
    assert config.model == "jev-latest"
    assert config.timeout_s == 2.0
    assert config.endpoint == "v1/systemone"


def test_jev_api_key_alone_uses_the_default_base():
    config = JudgeConfig.from_env({"JEV_API_KEY": "k"})
    assert config.source == "jev"
    assert config.base_url == "https://api.typesafe.ai"


def test_partial_pair_falls_back_to_jev_or_dry():
    assert JudgeConfig.from_env({"MC_JUDGE_BASE_URL": "https://x"}).source == "dry"
    config = JudgeConfig.from_env(
        {"MC_JUDGE_BASE_URL": "https://x", "JEV_BASE_URL": "https://jev.example"}
    )
    assert config.source == "jev"


def test_invalid_judge_settings_raise():
    with pytest.raises(JudgeConfigError):
        JudgeConfig.from_env({"MC_JUDGE_MODE": "always"})
    with pytest.raises(JudgeConfigError):
        JudgeConfig.from_env({"MC_JUDGE_PROTOCOL": "grpc"})
    with pytest.raises(JudgeConfigError):
        JudgeConfig.from_env({"MC_JUDGE_ALLOW_AUTO": "maybe"})
    with pytest.raises(JudgeConfigError):
        JudgeConfig.from_env({"MC_JUDGE_CALIBRATION_THRESHOLD": "2"})
    with pytest.raises(JudgeConfigError):
        JudgeConfig.from_env({"MC_JUDGE_CALIBRATION_TEMPERATURE": "0"})
    with pytest.raises(JudgeConfigError):
        JudgeConfig.from_env({"MC_MODEL_TIMEOUT_S": "0", "MC_JUDGE_BASE_URL": "https://x", "MC_JUDGE_MODEL": "m"})


def test_auto_ready_requires_every_documented_marker():
    base = dict(ENV_PAIR, MC_JUDGE_MODE="auto", MC_JUDGE_ALLOW_AUTO="1")
    assert JudgeConfig.from_env(base).auto_ready is False  # no temperature/threshold
    assert (
        JudgeConfig.from_env(
            dict(base, MC_JUDGE_CALIBRATION_TEMPERATURE="0.7")
        ).auto_ready
        is False
    )
    ready = JudgeConfig.from_env(
        dict(
            base,
            MC_JUDGE_CALIBRATION_TEMPERATURE="0.7",
            MC_JUDGE_CALIBRATION_THRESHOLD="0.6",
        )
    )
    assert ready.auto_ready is True
    assert JudgeConfig.from_env(dict(base, MC_JUDGE_ALLOW_AUTO="0")).auto_ready is False


def test_high_risk_skills_are_configurable():
    config = JudgeConfig.from_env(dict(ENV_PAIR, MC_HIGH_RISK_SKILLS="attack_mob, drop_item"))
    assert config.high_risk_skills == ("attack_mob", "drop_item")


# ---------------------------------------------------------------------------
# Generative answer parsing
# ---------------------------------------------------------------------------


def test_parse_generative_answer_valid():
    choice, confidence, probabilities = parse_generative_answer(
        '{"choice":"follow","confidence":0.8,"probabilities":{"follow":0.8,"other":0.2}}',
        ["follow", "other"],
    )
    assert choice == "follow"
    assert confidence == 0.8
    assert probabilities == {"follow": 0.8, "other": 0.2}


def test_parse_generative_answer_probabilities_optional():
    choice, confidence, probabilities = parse_generative_answer(
        '{"choice":"follow","confidence":0.5}', ["follow", "other"]
    )
    assert choice == "follow" and probabilities == {}


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[]",
        '{"choice":"fly","confidence":0.5}',
        '{"choice":"follow"}',
        '{"choice":"follow","confidence":2}',
        '{"choice":"follow","confidence":"0.5"}',
        '{"choice":"follow","confidence":0.5,"extra":1}',
        '{"choice":"follow","confidence":0.5,"probabilities":{"unknown":1}}',
        '{"choice":"follow","confidence":0.5,"probabilities":{"follow":0.9,"other":0.9}}',
        '{"choice":"follow","confidence":0.5,"probabilities":{"follow":true}}',
    ],
)
def test_parse_generative_answer_rejects_bad_answers(text):
    with pytest.raises(JudgeResponseError):
        parse_generative_answer(text, ["follow", "other"])


# ---------------------------------------------------------------------------
# Service creation / dry run
# ---------------------------------------------------------------------------


def test_judge_is_not_created_without_the_flag():
    assert JudgeService.create(enabled=False, env=ENV_PAIR) is None
    assert JudgeService.create(enabled=True, env=ENV_PAIR, stub_or_replay=True) is None


def test_dry_run_service_is_created_without_network():
    service = JudgeService.create(enabled=True, env=ENV_DRY)
    assert service is not None
    verdict = service.decide(candidates=candidates(), state_text="跟着我")
    assert verdict.choice == "other"
    assert verdict.source == "dry_run"
    assert verdict.auto is False and verdict.escalated is True
    service.close()


def test_openai_pair_creates_a_generative_client():
    service = JudgeService.create(enabled=True, env=ENV_PAIR)
    assert service is not None
    assert service.config.protocol == "openai"
    service.close()


def test_typed_pair_creates_a_typed_client():
    service = JudgeService.create(enabled=True, env=ENV_TYPED)
    assert service is not None
    assert service.config.protocol == "typed"
    service.close()


# ---------------------------------------------------------------------------
# Generative adapter
# ---------------------------------------------------------------------------


def transport_sequence(*responses):
    queue = list(responses)
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return queue.pop(0) if len(queue) > 1 else queue[0]

    return httpx.MockTransport(handler), calls


def openai_service(answer: str, *, mode="shadow", allow_auto=False, threshold=None, temperature=None):
    config = JudgeConfig(
        source="pair",
        protocol="openai",
        base_url="https://judge.example/v1",
        model="judge-model",
        api_key="k",
        endpoint="v1/systemone",
        timeout_s=10.0,
        mode=mode,
        allow_auto=allow_auto,
        temperature=temperature,
        threshold=threshold,
        high_risk_skills=("collect_blocks",),
    )
    transport, calls = transport_sequence(
        httpx.Response(200, json={"choices": [{"message": {"content": answer}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
    )
    client = ModelClient(
        base_url="https://judge.example/v1",
        model="judge-model",
        transport=transport,
        thinking="disabled",
    )
    service = JudgeService(config, generative=client)
    return service, calls


def test_generative_verdict_is_self_report_and_not_calibrated():
    service, calls = openai_service('{"choice":"follow","confidence":0.8}')
    verdict = service.decide(candidates=candidates(), state_text="跟着我", deadline=1e18)
    assert verdict is not None
    assert verdict.choice == "follow"
    assert verdict.source == "self_report"
    assert verdict.calibrated is False
    assert verdict.auto is False and verdict.escalated is True
    assert verdict.score == pytest.approx(0.8)
    body = json.loads(calls[0].content)
    assert body["max_tokens"] == 160
    assert body["thinking"] == {"type": "disabled"}
    assert "candidate" in body["messages"][1]["content"] or "候选" in body["messages"][1]["content"]


def test_generative_bad_answer_escalates_to_l3():
    service, _ = openai_service("I think follow is best")
    assert service.decide(candidates=candidates(), state_text="跟着我") is None


def test_generative_other_never_auto_executes():
    service, _ = openai_service(
        '{"choice":"other","confidence":0.99}',
        mode="auto",
        allow_auto=True,
        threshold=0.5,
        temperature=0.5,
    )
    verdict = service.decide(candidates=candidates(), state_text="未知请求")
    assert verdict is not None
    assert verdict.auto is False and verdict.choice == "other"


def test_generative_auto_requires_all_markers():
    service, _ = openai_service('{"choice":"follow","confidence":0.95}')
    verdict = service.decide(candidates=candidates(), state_text="跟着我")
    assert verdict.auto is False
    assert service.may_auto("follow", 0.95, candidates().get("follow")) is False


def test_generative_auto_allowed_for_low_risk_with_every_marker():
    service, _ = openai_service(
        '{"choice":"follow","confidence":0.95}',
        mode="auto",
        allow_auto=True,
        threshold=0.5,
        temperature=0.7,
    )
    verdict = service.decide(candidates=candidates(), state_text="跟着我")
    assert verdict.auto is True and verdict.escalated is False


def test_high_risk_candidate_is_never_auto():
    service, _ = openai_service(
        '{"choice":"collect_blocks","confidence":0.99}',
        mode="auto",
        allow_auto=True,
        threshold=0.5,
        temperature=0.7,
    )
    verdict = service.decide(candidates=candidates(), state_text="采集")
    assert verdict.auto is False
    assert service.may_auto("collect_blocks", 0.99, candidates().get("collect_blocks")) is False


def test_judge_model_error_escalates_to_l3():
    config = JudgeConfig(
        source="pair",
        protocol="openai",
        base_url="https://judge.example",
        model="m",
        api_key=None,
        endpoint="v1/systemone",
        timeout_s=1.0,
    )
    transport, _ = transport_sequence(httpx.Response(401, json={}))
    client = ModelClient(base_url="https://judge.example", model="m", transport=transport)
    service = JudgeService(config, generative=client)
    assert service.decide(candidates=candidates(), state_text="x") is None


# ---------------------------------------------------------------------------
# Typed adapter
# ---------------------------------------------------------------------------


def typed_service(envelope: dict, *, config=None, budget=None, limiter=None):
    config = config or JudgeConfig(
        source="pair",
        protocol="typed",
        base_url="https://judge.example",
        model="judge-typed",
        api_key="k",
        endpoint="v1/systemone",
        timeout_s=2.0,
        mode="shadow",
        high_risk_skills=("collect_blocks",),
    )
    transport, calls = transport_sequence(httpx.Response(200, json=envelope))
    client = TypedJudgeClient(
        base_url="https://judge.example",
        endpoint="v1/systemone",
        api_key="k",
        model="judge-typed",
        transport=transport,
    )
    return JudgeService(config, typed=client, budget=budget, limiter=limiter), calls


def typed_envelope(choice="follow", probabilities=None, **extra):
    payload = {
        "answers": {
            "answer": {
                "choice": choice,
                "confidence": 0.8,
                "probabilities": probabilities or {"follow": 0.9, "collect_blocks": 0.05, "other": 0.05},
            }
        },
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    payload["answers"]["answer"].update(extra)
    return payload


def test_typed_verdict_uses_temperature_scaled_score():
    service, calls = typed_service(typed_envelope())
    verdict = service.decide(candidates=candidates(), state_text="跟着我", deadline=1e18)
    assert verdict is not None
    assert verdict.source == "typed" and verdict.calibrated is False
    assert verdict.choice == "follow"
    assert verdict.score == pytest.approx(0.9)  # temperature unset -> raw probability
    body = json.loads(calls[0].content)
    assert body["questions"]["answer"]["type"] == "choice"
    assert "follow" in body["questions"]["answer"]["criteria"]
    assert "other" in body["questions"]["answer"]["criteria"]


def test_typed_temperature_scaling():
    service, _ = typed_service(
        typed_envelope(probabilities={"follow": 0.81, "collect_blocks": 0.09, "other": 0.1}),
        config=None,
    )
    service.config = JudgeConfig(
        source="pair",
        protocol="typed",
        base_url="https://judge.example",
        model="judge-typed",
        api_key="k",
        endpoint="v1/systemone",
        timeout_s=2.0,
        mode="shadow",
        temperature=0.5,
        high_risk_skills=("collect_blocks",),
    )
    verdict = service.decide(candidates=candidates(), state_text="跟着我", deadline=1e18)
    expected = temperature_scaled_score(
        {"follow": 0.81, "collect_blocks": 0.09, "other": 0.1}, "follow", 0.5
    )
    assert verdict.score == pytest.approx(expected)


def test_typed_score_ignores_the_provider_score_legend():
    envelope = typed_envelope(probabilities={"follow": 0.8, "collect_blocks": 0.1, "other": 0.1}, score=8.0)
    service, _ = typed_service(envelope)
    service.config = JudgeConfig(
        source="pair",
        protocol="typed",
        base_url="https://judge.example",
        model="judge-typed",
        api_key="k",
        endpoint="v1/systemone",
        timeout_s=2.0,
        mode="shadow",
        temperature=0.5,
        high_risk_skills=("collect_blocks",),
    )
    verdict = service.decide(candidates=candidates(), state_text="跟着我", deadline=1e18)
    expected = temperature_scaled_score(
        {"follow": 0.8, "collect_blocks": 0.1, "other": 0.1}, "follow", 0.5
    )
    assert verdict.score == pytest.approx(expected)
    assert verdict.score != 8.0


def test_typed_endpoint_join_preserves_prefix():
    assert join_endpoint("https://api.typesafe.ai", "v1/systemone") == "https://api.typesafe.ai/v1/systemone"
    assert join_endpoint("https://x/api", "v1/systemone") == "https://x/api/v1/systemone"
    assert join_endpoint("https://x", "https://y/v1") == "https://y/v1"


def test_typed_distribution_validation():
    assert validate_distribution({"a": 0.8, "b": 0.2}, ["a", "b"], "a") == {"a": 0.8, "b": 0.2}
    with pytest.raises(TypedJudgeError):
        validate_distribution({"a": 0.8}, ["a", "b"], "a")
    with pytest.raises(TypedJudgeError):
        validate_distribution({"a": 0.8, "b": 0.3}, ["a", "b"], "a")
    with pytest.raises(TypedJudgeError):
        validate_distribution({"a": 0.2, "b": 0.8}, ["a", "b"], "a")
    with pytest.raises(TypedJudgeError):
        validate_distribution({"a": 1.2, "b": -0.2}, ["a", "b"], "a")


def test_typed_choice_not_argmax_escalates():
    envelope = typed_envelope(choice="follow", probabilities={"follow": 0.2, "collect_blocks": 0.7, "other": 0.1})
    service, _ = typed_service(envelope)
    assert service.decide(candidates=candidates(), state_text="x") is None


def test_typed_http_error_escalates():
    config = JudgeConfig(
        source="pair",
        protocol="typed",
        base_url="https://judge.example",
        model="m",
        api_key=None,
        endpoint="v1/systemone",
        timeout_s=1.0,
    )
    transport, _ = transport_sequence(httpx.Response(500, json={}))
    client = TypedJudgeClient(base_url="https://judge.example", model="m", transport=transport)
    service = JudgeService(config, typed=client)
    assert service.decide(candidates=candidates(), state_text="x") is None


def test_typed_judge_charges_the_shared_budget():
    budget = BudgetLedger(
        limit_usd=1.0,
        prices=PriceTable({"judge-typed": (0.5, 1.5)}, default=(0.5, 1.5)),
    )
    service, _ = typed_service(typed_envelope(), budget=budget)
    verdict = service.decide(candidates=candidates(), state_text="跟着我", deadline=1e18)
    assert verdict is not None
    assert budget.rolling_spent_usd() > 0
    assert budget.by_model().get("judge-typed", 0) > 0


def test_typed_judge_uses_the_shared_inference_limiter():
    class CountingLimiter:
        def __init__(self):
            self.acquired = 0
            self.released = 0

        def acquire(self, deadline=None):
            self.acquired += 1

        def release(self):
            self.released += 1

    limiter = CountingLimiter()
    service, _ = typed_service(typed_envelope(), limiter=limiter)
    verdict = service.decide(candidates=candidates(), state_text="跟着我", deadline=1e18)
    assert verdict is not None
    assert limiter.acquired == limiter.released == 1


def test_temperature_scaled_score_handles_zero_and_identity():
    probabilities = {"a": 0.0, "b": 0.7, "c": 0.3}
    assert temperature_scaled_score(probabilities, "a", 0.5) == 0.0
    assert temperature_scaled_score(probabilities, "b", 1.0) == pytest.approx(0.7)
    hot = temperature_scaled_score(probabilities, "b", 10.0)
    assert 1 / 3 < hot < 0.7  # flattened towards uniform over non-zero labels
    with pytest.raises(TypedJudgeError):
        temperature_scaled_score(probabilities, "missing", 0.5)


def test_dry_run_and_local_rule_judges_never_claim_calibration():
    from mc_planner.local_judge import DryRunJudge, LocalJudge

    candidate_set = candidates()
    dry = DryRunJudge().decide(candidate_set, "跟着我")
    assert dry.choice == "other"
    assert dry.calibrated is False
    assert dry.source == "dry_run"
    rule = LocalJudge().decide(candidate_set, "跟着我")
    assert rule.choice == "follow"
    assert rule.calibrated is False
    assert rule.source == "rule"
    assert abs(sum(rule.probabilities.values()) - 1.0) < 1e-9


def test_candidate_parsing_is_tolerant_and_marks_high_risk():
    parsed = parse_candidates(
        {
            "candidates": [
                {"skillId": "collect_blocks", "params": {"block": "oak_log"}, "title": "采集"},
                {"skillId": "follow", "params": {}, "skillId": "follow"},
                {"skillId": "follow", "params": {"distance": 3}},
                {"bogus": True},
            ],
            "diagnoses": [{"skillId": "x", "ok": False}],
        },
        high_risk_skills=("collect_blocks",),
    )
    labels = parsed.labels
    assert labels[0] == "collect_blocks" and parsed.get("collect_blocks").high_risk
    assert "other" in labels
    assert len(labels) == len(set(labels))
    assert parsed.diagnoses[0]["skillId"] == "x"


def test_candidates_always_include_other():
    parsed = parse_candidates({"candidates": [{"skillId": "follow", "params": {}}]})
    assert "other" in parsed.labels
    assert parsed.candidates[-1].skill_id == "other"
