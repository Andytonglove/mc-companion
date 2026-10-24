"""Configuration template checks: spec 3.3 exactly, placeholders only."""

from __future__ import annotations

from pathlib import Path

PLANNER_DIR = Path(__file__).resolve().parents[1]
ENV_EXAMPLE = PLANNER_DIR / ".env.example"

SPEC_3_3_KEYS = [
    "MC_BRIDGE_URL",
    "MC_MODEL_MODE",
    "MC_CHECKPOINT",
    "LLM_BASE_URL",
    "LLM_API_KEY",
    "LLM_MODEL",
    "LLM_THINKING",
    "MC_MODEL_TIMEOUT_S",
    "MC_INFERENCE_RPM",
    "MC_INFERENCE_MAX_CONCURRENCY",
    "MC_BUDGET_USD",
    "LLM_INPUT_USD_PER_M",
    "LLM_OUTPUT_USD_PER_M",
    "MC_JUDGE_PROTOCOL",
    "MC_JUDGE_BASE_URL",
    "MC_JUDGE_MODEL",
    "MC_JUDGE_API_KEY",
    "MC_JUDGE_ENDPOINT",
    "MC_JUDGE_INPUT_USD_PER_M",
    "MC_JUDGE_OUTPUT_USD_PER_M",
    "MC_JUDGE_MODE",
    "MC_JUDGE_ALLOW_AUTO",
    "MC_JUDGE_CALIBRATION_TEMPERATURE",
    "MC_JUDGE_CALIBRATION_THRESHOLD",
    "MC_HIGH_RISK_SKILLS",
    "JEV_BASE_URL",
    "JEV_API_KEY",
    "JEV_MODEL",
    "JEV_ENDPOINT",
]


def parse_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip()
    return values


def test_env_example_matches_spec_three_three_exactly():
    values = parse_env(ENV_EXAMPLE)
    assert list(values) == SPEC_3_3_KEYS


def test_env_example_contains_no_real_credentials():
    values = parse_env(ENV_EXAMPLE)
    assert values["LLM_API_KEY"] == "只在本机填写"
    assert values["MC_JUDGE_API_KEY"] == ""
    assert values["JEV_API_KEY"] == ""
    for value in values.values():
        assert "sk-" not in value.lower()
        assert "password" not in value.lower()
        assert "token" not in value.lower()


def test_env_example_never_contains_a_model_or_endpoint_from_this_machine():
    text = ENV_EXAMPLE.read_text(encoding="utf-8")
    assert "bmb" not in text.lower()
    assert "deepseek-v4" not in text.lower()
    assert "localhost" not in text.lower()


def test_requirements_pin_only_direct_dependencies():
    requirements = (PLANNER_DIR / "requirements.in").read_text(encoding="utf-8")
    dev_requirements = (PLANNER_DIR / "requirements-dev.in").read_text(encoding="utf-8")
    runtime_lines = [
        line for line in requirements.splitlines() if line.strip() and not line.startswith("#")
    ]
    assert runtime_lines == ["httpx==0.28.1", "python-dotenv==1.2.4"]
    dev_lines = [
        line
        for line in dev_requirements.splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert dev_lines == [
        "-r requirements.in",
        "pytest==8.3.4",
        "jsonschema==4.23.0",
    ]
    assert "--hash" not in requirements + dev_requirements
