import math

import pytest

from mc_judge.envelope import EnvelopeError, build_answer, normalize, parse_request


def payload(**overrides):
    base = {
        "state": "主人说：跟着我",
        "model": "local-test",
        "questions": {
            "answer": {
                "type": "choice",
                "instructions": "选已绑定动作或 other",
                "criteria": {"follow": "跟随3秒 distance=3", "other": "不适用"},
            }
        },
    }
    base.update(overrides)
    return base


def test_valid_envelope_parses():
    question = parse_request(payload())
    assert question.state == "主人说：跟着我"
    assert question.model == "local-test"
    assert question.criteria == {"follow": "跟随3秒 distance=3", "other": "不适用"}


@pytest.mark.parametrize(
    "override,needle",
    [
        ({"state": ""}, "state"),
        ({"questions": {}}, "questions"),
        ({"questions": {"a": {"type": "score", "criteria": {"x": "y"}}}}, "unsupported"),
        ({"questions": {"a": {"type": "choice", "criteria": {}}}}, "criteria"),
        ({"questions": {"a": {"type": "choice", "criteria": {"x": 1}}}}, "criteria[x]"),
        ({"questions": {"a": {"type": "choice", "criteria": {"x": "y"}}, "b": {"type": "choice", "criteria": {"x": "y"}}}}, "exactly one"),
    ],
)
def test_invalid_envelopes_are_rejected(override, needle):
    with pytest.raises(EnvelopeError) as info:
        parse_request(payload(**override))
    assert needle in str(info.value)


def test_answer_is_a_distribution_over_exactly_the_criteria():
    question = parse_request(payload())
    answer = build_answer(question, {"follow": 3.0, "other": 0.2}, usage={"prompt_tokens": 10})
    body = answer["answers"]["answer"]
    assert set(body["probabilities"]) == {"follow", "other"}
    assert math.isclose(sum(body["probabilities"].values()), 1.0, abs_tol=1e-9)
    assert body["choice"] == "follow"
    assert math.isclose(body["confidence"], body["probabilities"]["follow"])
    assert answer["usage"]["prompt_tokens"] == 10


def test_normalize_handles_negative_and_zero_scores():
    assert normalize({"a": -1, "b": 0}, ["a", "b"]) == {"a": 0.5, "b": 0.5}
    assert normalize({"a": float("nan"), "b": 1}, ["a", "b"]) == {"a": 0.0, "b": 1.0}
