"""Daemon CLI, configuration, environment and end-to-end --once tests."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time

import pytest

from mc_planner import daemon, verify_model
from mc_planner.arbiter.checkpoint import CheckpointStore, new_state
from mc_planner.arbiter.judge import JudgeService
from mc_planner.arbiter.replay import OfflinePlanner, ReplayPlanner, StubPlanner
from mc_planner.model_client import ModelHTTPError, ModelResult

from fake_server import make_server

from pathlib import Path
from helpers import make_command


def missing_env_file(tmp_path):
    return str(tmp_path / "no-such.env")


def base_args(tmp_path, server_url, *extra, checkpoint=True):
    args = [
        "--base-url",
        server_url,
        "--env-file",
        missing_env_file(tmp_path),
        "--poll-ms",
        "10",
        "--once",
        "--once-timeout",
        "10",
    ]
    if checkpoint:
        args += ["--checkpoint", str(tmp_path / "coordinator.json")]
    args += list(extra)
    return args


# ---------------------------------------------------------------------------
# Parser / runtime configuration
# ---------------------------------------------------------------------------


def test_parser_defaults_match_the_spec_surface():
    options = daemon.build_parser().parse_args([])
    assert options.base_url is None
    assert options.env_file == ".env"
    assert options.checkpoint is None
    assert options.planning_timeout == 10.0
    assert options.poll_ms == 200
    assert options.once is False
    assert options.duration is None
    assert options.judge is False
    assert options.plans_file is None
    assert options.stub is False
    assert options.no_feedback is False
    assert options.out is None


def test_default_checkpoint_is_planner_runs_relative_to_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    options = daemon.build_parser().parse_args([])
    runtime = daemon.build_runtime(options, {"MC_MODEL_MODE": "offline"})
    assert str(runtime.checkpoint.path) == "planner/runs/coordinator.json"


@pytest.mark.parametrize("value", ["0", "-1", "10.1", "11"])
def test_invalid_planning_timeout_is_rejected(tmp_path, value):
    options = daemon.build_parser().parse_args(["--planning-timeout", value])
    with pytest.raises(daemon.ConfigError):
        daemon.build_runtime(options, {})


def test_invalid_model_mode_is_rejected():
    options = daemon.build_parser().parse_args([])
    with pytest.raises(daemon.ConfigError):
        daemon.build_runtime(options, {"MC_MODEL_MODE": "turbo"})


def test_poll_ms_is_clamped_with_a_warning():
    options = daemon.build_parser().parse_args(["--poll-ms", "5000"])
    runtime = daemon.build_runtime(options, {"MC_MODEL_MODE": "offline"})
    assert runtime.coordinator_config.poll_ms == 1000
    assert any("clamped" in warning for warning in runtime.warnings)


def test_poll_ms_low_value_is_clamped():
    options = daemon.build_parser().parse_args(["--poll-ms", "1"])
    runtime = daemon.build_runtime(options, {"MC_MODEL_MODE": "offline"})
    assert runtime.coordinator_config.poll_ms == 10


def test_online_without_model_degrades_to_offline_with_a_warning():
    options = daemon.build_parser().parse_args([])
    runtime = daemon.build_runtime(options, {})
    assert isinstance(runtime.planner, OfflinePlanner)
    assert runtime.model_client is None
    assert runtime.coordinator_config.mode == "offline"
    assert any("L3 is disabled" in warning for warning in runtime.warnings)


def test_stub_mode_uses_the_stub_planner():
    options = daemon.build_parser().parse_args(["--stub"])
    runtime = daemon.build_runtime(options, {})
    assert isinstance(runtime.planner, StubPlanner)
    assert runtime.judge is None


def test_judge_is_never_created_for_stub_or_replay(tmp_path):
    plans = tmp_path / "plans.json"
    plans.write_text("[]", encoding="utf-8")
    env = {
        "MC_JUDGE_BASE_URL": "https://judge.example",
        "MC_JUDGE_MODEL": "judge",
    }
    options = daemon.build_parser().parse_args(["--stub", "--judge"])
    assert daemon.build_runtime(options, env).judge is None
    options = daemon.build_parser().parse_args(["--plans-file", str(plans), "--judge"])
    assert daemon.build_runtime(options, env).judge is None


def test_judge_is_created_in_online_mode_with_the_flag():
    env = {
        "MC_MODEL_MODE": "online",
        "LLM_BASE_URL": "https://llm.example/v1",
        "LLM_MODEL": "llm-model",
        "LLM_API_KEY": "secret-key",
        "MC_JUDGE_BASE_URL": "https://judge.example",
        "MC_JUDGE_MODEL": "judge",
        "MC_JUDGE_PROTOCOL": "openai",
    }
    options = daemon.build_parser().parse_args(["--judge"])
    runtime = daemon.build_runtime(options, env)
    try:
        assert isinstance(runtime.judge, JudgeService)
        assert runtime.model_client is not None
        assert "secret-key" not in repr(runtime.model_client)
    finally:
        runtime.judge.close()
        runtime.model_client.close()


def test_replay_mode_requires_a_plans_file():
    options = daemon.build_parser().parse_args(["--plans-file", "/nope/plans.json"])
    with pytest.raises((daemon.ConfigError, OSError)):
        daemon.build_runtime(options, {})


def test_replay_mode_with_invalid_json_is_a_config_error(tmp_path):
    plans = tmp_path / "bad.json"
    plans.write_text("{not json", encoding="utf-8")
    options = daemon.build_parser().parse_args(["--plans-file", str(plans)])
    with pytest.raises(daemon.ConfigError):
        daemon.build_runtime(options, {})


def test_stub_planner_covers_compound_goal_up_to_four_steps():
    planner = StubPlanner()
    result = planner.plan(
        request_text="采集4个橡木原木然后合成4个木板然后过来", deadline=time.monotonic() + 5
    )
    assert result.ok
    assert [step.skill_id for step in result.steps] == [
        "collect_blocks",
        "craft_item",
        "go_to_host",
    ]
    assert result.steps[0].params["count"] == 4


def test_replay_planner_loads_plan_file(tmp_path, monkeypatch):
    plans = tmp_path / "plans.json"
    plans.write_text(
        json.dumps(
            {
                "plans": [
                    {
                        "match": "看看背包",
                        "steps": [{"skill_id": "inventory", "params": {}}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    planner = ReplayPlanner.from_file(plans)
    result = planner.plan(request_text="看看背包", deadline=time.monotonic() + 5)
    assert result.ok
    assert result.steps[0].skill_id == "inventory"


def test_env_file_does_not_override_the_process_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("MC_MODEL_MODE", "offline")
    env_file = tmp_path / "planner.env"
    env_file.write_text("MC_MODEL_MODE=stub\nDAEMON_TEST_NEW_VAR=from_file\n", encoding="utf-8")
    monkeypatch.delenv("DAEMON_TEST_NEW_VAR", raising=False)
    daemon._load_env_file(str(env_file))
    assert os.environ["MC_MODEL_MODE"] == "offline"
    assert os.environ["DAEMON_TEST_NEW_VAR"] == "from_file"
    monkeypatch.delenv("DAEMON_TEST_NEW_VAR", raising=False)


# ---------------------------------------------------------------------------
# --once against a real localhost fake bridge
# ---------------------------------------------------------------------------


def test_once_end_to_end_posts_plan_and_feedback(tmp_path):
    with make_server() as server:
        out = tmp_path / "report.json"
        rc = daemon.main(
            base_args(tmp_path, server.url, "--stub", "--out", str(out)), env={}
        )
    assert rc == 0
    assert len(server.state.plans_received) == 1
    payload = server.state.plans_received[0]
    assert payload["steps"][0]["skillId"] == "collect_blocks"
    assert len(server.state.said) == 1
    assert server.state.said[0]["text"].startswith("完成了：")
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["sessionId"] == "s-http"
    assert report["planner"]["mode"] == "stub"
    assert report["commands"][0]["phase"] == "done"
    assert report["budget"]["rollingSpentUsd"] == 0


def test_once_offline_mode_does_not_plan(tmp_path):
    with make_server() as server:
        rc = daemon.main(
            base_args(tmp_path, server.url), env={"MC_MODEL_MODE": "offline"}
        )
    assert rc == 0
    assert server.state.plans_received == []
    assert server.state.acks and server.state.acks[0]["status"] == "failed"
    assert "规划失败" in server.state.said[0]["text"]


def test_once_no_feedback_suppresses_say(tmp_path):
    with make_server() as server:
        rc = daemon.main(
            base_args(tmp_path, server.url, "--stub", "--no-feedback"), env={}
        )
    assert rc == 0
    assert len(server.state.plans_received) == 1
    assert server.state.said == []


def test_once_replay_plans_file(tmp_path):
    plans = tmp_path / "plans.json"
    plans.write_text(
        json.dumps(
            [
                {
                    "match": "看看背包",
                    "steps": [{"skill_id": "inventory", "params": {}}],
                }
            ]
        ),
        encoding="utf-8",
    )
    with make_server(commands=[make_command(1, text="看看背包")]) as server:
        rc = daemon.main(
            base_args(tmp_path, server.url, "--plans-file", str(plans)), env={}
        )
    assert rc == 0
    assert server.state.plans_received[0]["steps"][0]["skillId"] == "inventory"
    assert server.state.said[0]["text"].startswith("完成了：")


def test_once_unreachable_bridge_exits_nonzero(tmp_path, capsys):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    rc = daemon.main(
        [
            "--base-url",
            f"http://127.0.0.1:{port}",
            "--env-file",
            missing_env_file(tmp_path),
            "--checkpoint",
            str(tmp_path / "coordinator.json"),
            "--once",
            "--stub",
        ],
        env={},
    )
    captured = capsys.readouterr()
    assert rc == 2
    assert "unreachable" in captured.err.lower() or "coordinator failed" in captured.err.lower()


def test_once_refuses_a_second_writer(tmp_path, capsys):
    with make_server() as server:
        holder = CheckpointStore(tmp_path / "coordinator.json").acquire()
        try:
            rc = daemon.main(base_args(tmp_path, server.url, "--stub"), env={})
        finally:
            holder.release()
    captured = capsys.readouterr()
    assert rc == 2
    assert "second writer" in captured.err


def test_once_does_not_write_secrets_to_the_report(tmp_path):
    with make_server() as server:
        out = tmp_path / "report.json"
        rc = daemon.main(
            base_args(tmp_path, server.url, "--stub", "--out", str(out)),
            env={"LLM_API_KEY": "super-secret-key"},
        )
    assert rc == 0
    assert "super-secret-key" not in out.read_text(encoding="utf-8")


def test_default_checkpoint_is_created_relative_to_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with make_server() as server:
        rc = daemon.main(
            [
                "--base-url",
                server.url,
                "--env-file",
                missing_env_file(tmp_path),
                "--poll-ms",
                "10",
                "--once",
                "--once-timeout",
                "10",
                "--stub",
            ],
            env={},
        )
    assert rc == 0
    assert (tmp_path / "planner" / "runs" / "coordinator.json").is_file()


def test_once_corrupt_checkpoint_is_not_reset(tmp_path, capsys):
    path = tmp_path / "coordinator.json"
    path.write_text("{broken", encoding="utf-8")
    with make_server() as server:
        rc = daemon.main(base_args(tmp_path, server.url, "--stub"), env={})
    captured = capsys.readouterr()
    assert rc == 2
    assert "corrupt" in captured.err.lower()
    assert path.read_text(encoding="utf-8") == "{broken"


# ---------------------------------------------------------------------------
# verify_model
# ---------------------------------------------------------------------------


def test_verify_model_requires_configuration(monkeypatch, capsys):
    for name in ("LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    rc = verify_model.main(["--env-file", "/nonexistent/.env"])
    assert rc == 2
    assert "LLM_BASE_URL" in capsys.readouterr().err


def test_verify_model_prints_metadata_and_never_the_key(monkeypatch, capsys):
    calls = {}

    class FakeClient:
        def __init__(self, **kwargs):
            calls["init"] = kwargs

        def complete(self, messages, *, max_tokens, deadline, max_attempts=None):
            calls["complete"] = {
                "messages": messages,
                "max_tokens": max_tokens,
                "max_attempts": max_attempts,
            }
            return ModelResult(
                content="OK",
                usage={"prompt_tokens": 3, "completion_tokens": 1},
                latency_ms=12.5,
                attempts=1,
                model="fake-model",
                status_code=200,
            )

        def close(self):
            calls["closed"] = True

    monkeypatch.setattr(verify_model, "ModelClient", FakeClient)
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.example/api/v1")
    monkeypatch.setenv("LLM_MODEL", "fake-model")
    monkeypatch.setenv("LLM_API_KEY", "super-secret-key")
    rc = verify_model.main(["--env-file", "/nonexistent/.env"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "verify_model: OK" in captured.out
    assert "latency_ms=" in captured.out and "model=fake-model" in captured.out
    assert "super-secret-key" not in captured.out + captured.err
    assert calls["complete"]["max_attempts"] == 1
    assert calls["closed"] is True


def test_verify_model_failure_returns_one(monkeypatch, capsys):
    class FailingClient:
        def __init__(self, **kwargs):
            pass

        def complete(self, *args, **kwargs):
            raise ModelHTTPError("bad", status=500)

        def close(self):
            pass

    monkeypatch.setattr(verify_model, "ModelClient", FailingClient)
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.example")
    monkeypatch.setenv("LLM_MODEL", "m")
    rc = verify_model.main(["--env-file", "/nonexistent/.env"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "FAILED" in captured.err
    assert "category=http" in captured.err


def test_duration_mode_exits_after_the_window(tmp_path):
    with make_server(commands=[]) as server:
        out = tmp_path / "duration-report.json"
        rc = daemon.main(
            [
                "--base-url",
                server.url,
                "--env-file",
                missing_env_file(tmp_path),
                "--checkpoint",
                str(tmp_path / "duration.json"),
                "--poll-ms",
                "10",
                "--stub",
                "--duration",
                "0.2",
                "--out",
                str(out),
            ],
            env={},
        )
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["planner"]["mode"] == "stub"
    assert report["polls"] >= 1


def test_module_entry_points_are_importable_and_print_help():
    planner_dir = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(planner_dir / "src")
    for module, needle in (
        ("mc_planner.daemon", "--planning-timeout"),
        ("mc_planner.verify_model", "--env-file"),
    ):
        result = subprocess.run(
            [sys.executable, "-B", "-m", module, "--help"],
            cwd=str(planner_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stderr
        assert needle in result.stdout
