"""Contract tests for :mod:`mc_rl.env` against an in-process fake bridge."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from support import (
    ACTION_NVEC,
    FEATURE_NAMES,
    TEST_TOKEN,
    FakeBridge,
    valid_health,
)

from mc_rl import env as env_module
from mc_rl.env import (
    ACTION_NVEC as ENV_ACTION_NVEC,
    FEATURE_NAMES as ENV_FEATURE_NAMES,
    MinecraftEnv,
    EnvClosedError,
    EnvConfigError,
    EnvConflictError,
    EnvFaultedError,
    EnvNotReadyError,
    EnvProtocolError,
    EnvTransportError,
    load_token,
    resolve_token,
    validate_base_url,
)


def _headers(entry) -> dict[str, str]:
    return {key.lower(): value for key, value in entry["headers"].items()}


class SpacesAndNamesTest(unittest.TestCase):
    def test_exact_feature_names_and_spaces(self) -> None:
        bridge = FakeBridge()
        env = bridge.make_env()
        try:
            self.assertEqual(list(FEATURE_NAMES), list(ENV_FEATURE_NAMES))
            self.assertEqual(len(FEATURE_NAMES), 48)
            self.assertEqual(FEATURE_NAMES[0], "selfHealth")
            self.assertEqual(FEATURE_NAMES[2], "distance")
            self.assertEqual(FEATURE_NAMES[31], "hasWeapon")
            self.assertEqual(FEATURE_NAMES[47], "courseProgress")
            self.assertEqual(env.observation_space.shape, (48,))
            self.assertEqual(env.observation_space.dtype, np.float32)
            self.assertEqual(env.action_space.nvec.tolist(), [3, 3, 5, 3, 2, 2, 2, 2])
            self.assertEqual(env.action_space.dtype, np.int64)
            self.assertEqual(env.protocol_version, "mc-rl-v2")
            self.assertEqual(env.feature_names, list(FEATURE_NAMES))
            self.assertEqual(list(ENV_ACTION_NVEC), [3, 3, 5, 3, 2, 2, 2, 2])
        finally:
            env.close()


class BaseUrlTest(unittest.TestCase):
    def test_accepts_loopback_roots(self) -> None:
        self.assertEqual(validate_base_url("http://127.0.0.1:8890"), "http://127.0.0.1:8890")
        self.assertEqual(validate_base_url("http://127.0.0.1:8890/"), "http://127.0.0.1:8890")
        self.assertEqual(validate_base_url("http://localhost:8890"), "http://localhost:8890")
        self.assertEqual(validate_base_url("http://[::1]:8890"), "http://[::1]:8890")

    def test_rejects_non_loopback_and_url_components(self) -> None:
        bad = [
            "https://127.0.0.1:8890",
            "http://example.com:8890",
            "http://localhost.evil.test:8890",
            "http://user:pass@127.0.0.1:8890",
            "http://127.0.0.1:8890/reset",
            "http://127.0.0.1:8890?x=1",
            "http://127.0.0.1:8890#frag",
            "http://127.0.0.1:0",
            "not-a-url",
            "",
        ]
        for candidate in bad:
            with self.subTest(candidate=candidate):
                with self.assertRaises(EnvConfigError):
                    validate_base_url(candidate)


class TokenResolutionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.explicit_file = self.dir / "explicit.txt"
        self.explicit_file.write_text("EXPLICITFILE\n", encoding="utf-8")
        self.env_file = self.dir / "env.txt"
        self.env_file.write_text("ENVFILE\n", encoding="utf-8")
        self.default_file = self.dir / "default.txt"
        self.default_file.write_text("DEFAULTFILE\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_precedence_order(self) -> None:
        environ = {"MC_RL_TOKEN": "ENVTOKEN", "MC_RL_TOKEN_FILE": str(self.env_file)}
        self.assertEqual(
            resolve_token("EXPLICIT", str(self.explicit_file), environ=environ),
            "EXPLICIT",
        )
        self.assertEqual(resolve_token(None, str(self.explicit_file), environ=environ), "ENVTOKEN")
        self.assertEqual(
            resolve_token(None, str(self.explicit_file), environ={}),
            "EXPLICITFILE",
        )
        self.assertEqual(
            resolve_token(None, None, environ={"MC_RL_TOKEN_FILE": str(self.env_file)}),
            "ENVFILE",
        )
        self.assertEqual(
            resolve_token(None, None, environ={}, default_file=self.default_file),
            "DEFAULTFILE",
        )
        self.assertEqual(load_token("EXPLICIT", environ=environ), "EXPLICIT")

    def test_empty_env_token_falls_through(self) -> None:
        self.assertEqual(
            resolve_token(
                None,
                None,
                environ={"MC_RL_TOKEN": "   ", "MC_RL_TOKEN_FILE": str(self.env_file)},
            ),
            "ENVFILE",
        )

    def test_missing_token_file_mentions_path_not_contents(self) -> None:
        missing = self.dir / "missing.txt"
        with self.assertRaises(EnvConfigError) as ctx:
            resolve_token(None, str(missing), environ={})
        message = str(ctx.exception)
        self.assertIn(str(missing), message)
        self.assertNotIn(TEST_TOKEN, message)

    def test_invalid_token_is_not_echoed(self) -> None:
        secret = "bad token with spaces"
        with self.assertRaises(EnvConfigError) as ctx:
            resolve_token(secret, environ={})
        self.assertNotIn(secret, str(ctx.exception))

    def test_token_never_in_repr_or_errors(self) -> None:
        bridge = FakeBridge()
        secret = "VERY-SECRET-TOKEN-VALUE"
        bridge.token = secret
        env = bridge.make_env(token=secret)
        try:
            self.assertNotIn(secret, repr(env))
            self.assertNotIn(secret, str(env.observation_space))
        finally:
            env.close()


class HeadersAndClientIdTest(unittest.TestCase):
    def test_token_and_per_instance_client_id_sent(self) -> None:
        bridge = FakeBridge()
        env_one = bridge.make_env()
        env_two = bridge.make_env()
        try:
            env_one.reset(seed=1)
            env_two.reset(seed=2)
            self.assertRegex(env_one.client_id, r"^[A-Za-z0-9_-]{8,128}$")
            self.assertRegex(env_two.client_id, r"^[A-Za-z0-9_-]{8,128}$")
            self.assertNotEqual(env_one.client_id, env_two.client_id)
            resets = [entry for entry in bridge.requests if entry["path"] == "/reset"]
            self.assertEqual(len(resets), 2)
            for entry in resets:
                headers = _headers(entry)
                self.assertEqual(headers["x-training-token"], TEST_TOKEN)
                self.assertRegex(headers["x-training-client"], r"^[A-Za-z0-9_-]{8,128}$")
        finally:
            env_one.close()
            env_two.close()

    def test_health_compatible_does_not_send_client_header(self) -> None:
        bridge = FakeBridge()
        env = bridge.make_env()
        try:
            env.check_health()
            health_requests = [entry for entry in bridge.requests if entry["path"] == "/health"]
            self.assertEqual(len(health_requests), 1)
            self.assertNotIn("x-training-client", _headers(health_requests[0]))
        finally:
            env.close()


class ResetStepContractTest(unittest.TestCase):
    def test_explicit_and_derived_seeds(self) -> None:
        bridge = FakeBridge()
        env = bridge.make_env(seed=123)
        try:
            env.reset(seed=7)
            self.assertEqual(bridge.last_seed, 7)
            env.reset()
            derived_one = bridge.last_seed
            env.reset()
            derived_two = bridge.last_seed
            self.assertIsNotNone(derived_one)
            self.assertIsNotNone(derived_two)
            self.assertTrue(0 <= derived_one < 2**31)
            self.assertTrue(0 <= derived_two < 2**31)
            self.assertNotEqual(derived_one, derived_two)
            env.reset(seed=np.int64(11))
            self.assertEqual(bridge.last_seed, 11)
        finally:
            env.close()

    def test_bad_seeds_rejected_locally(self) -> None:
        bridge = FakeBridge()
        env = bridge.make_env()
        try:
            for bad_seed in (True, -1, 2**53, 1.5, "7"):
                with self.subTest(seed=bad_seed):
                    with self.assertRaises(EnvConfigError):
                        env.reset(seed=bad_seed)
            self.assertEqual(bridge.reset_calls, 0)
        finally:
            env.close()

    def test_stage_option_and_validation(self) -> None:
        bridge = FakeBridge()
        env = bridge.make_env()
        try:
            _, info = env.reset(seed=3, options={"stage": "pursuit"})
            self.assertEqual(bridge.last_stage, "pursuit")
            self.assertEqual(info["stage"], "pursuit")
            self.assertEqual(env.stage, "pursuit")
            with self.assertRaises(EnvConfigError):
                env.reset(seed=4, options={"stage": "flying"})
            with self.assertRaises(EnvConfigError):
                env.reset(seed=4, options={"unexpected": 1})
        finally:
            env.close()

    def test_reset_response_contract_failures(self) -> None:
        cases = {
            "bad_step_id": {
                "observation": [0.0] * 32,
                "info": {"episodeId": "ep-x", "stepId": 3},
            },
            "missing_episode": {"observation": [0.0] * 32, "info": {}},
            "bad_obs": {"observation": [0.0] * 31, "info": {"episodeId": "ep-x", "stepId": 0}},
            "out_of_range": {
                "observation": [2.0] + [0.0] * 31,
                "info": {"episodeId": "ep-x", "stepId": 0},
            },
            "stage_mismatch": {
                "observation": [0.0] * 32,
                "info": {"episodeId": "ep-x", "stepId": 0, "stage": "pursuit"},
            },
        }
        for name, payload in cases.items():
            with self.subTest(case=name):
                bridge = FakeBridge()
                env = bridge.make_env()
                bridge.reset_payload = payload
                try:
                    with self.assertRaises(EnvProtocolError):
                        env.reset(seed=1, options={"stage": "stationary"})
                    self.assertIsNone(env.episode_id)
                finally:
                    env.close()

    def test_non_finite_observation_rejected(self) -> None:
        # JSON has no NaN literal; a bridge could still emit one and Python's
        # json.loads accepts it, so the client must reject it explicitly.
        bridge = FakeBridge()
        env = bridge.make_env()
        bridge.reset_raw = (
            b'{"observation":[NaN,' + b"0.0," * 30 + b'0.0],'
            b'"info":{"episodeId":"ep-nan","stepId":0}}'
        )
        try:
            with self.assertRaises(EnvProtocolError):
                env.reset(seed=1)
        finally:
            env.close()

    def test_action_validation_happens_before_http(self) -> None:
        bridge = FakeBridge()
        env = bridge.make_env()
        try:
            env.reset(seed=1)
            before = bridge.step_calls
            bad_actions = [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 5, 0, 0, 0],
                [-1, 0, 0, 0, 0, 0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                np.array([0, 0, 0, 0, 0]),  # shape
            ]
            for bad in bad_actions:
                with self.subTest(action=bad):
                    with self.assertRaises(EnvProtocolError):
                        env.step(bad)
            self.assertEqual(bridge.step_calls, before)
        finally:
            env.close()

    def test_step_ids_are_contiguous_and_actions_exact(self) -> None:
        bridge = FakeBridge(terminal_at=5)
        env = bridge.make_env()
        try:
            env.reset(seed=1)
            actions = [
                np.array([1, 0, 3, 0, 1, 0, 1, 0], dtype=np.int64),
                np.array([0, 1, 2, 1, 0, 0, 0, 1], dtype=np.int64),
            ]
            for index, action in enumerate(actions, start=1):
                _, _, terminated, truncated, info = env.step(action)
                self.assertFalse(terminated or truncated)
                self.assertEqual(info["stepId"], index)
                self.assertEqual(env.last_step_id, index)
            step_payloads = [entry["body"] for entry in bridge.requests if entry["path"] == "/step"]
            self.assertEqual([payload["stepId"] for payload in step_payloads], [1, 2])
            self.assertEqual(step_payloads[0]["action"], [1, 0, 3, 0, 1, 0, 1, 0])
            self.assertEqual(step_payloads[0]["episodeId"], env.episode_id)
        finally:
            env.close()

    def test_step_before_reset_and_after_terminal_rejected(self) -> None:
        bridge = FakeBridge(terminal_at=1)
        env = bridge.make_env()
        try:
            with self.assertRaises(EnvProtocolError):
                env.step(np.zeros(len(ACTION_NVEC), dtype=np.int64))
            env.reset(seed=1)
            _, _, terminated, _, _ = env.step(np.zeros(len(ACTION_NVEC), dtype=np.int64))
            self.assertTrue(terminated)
            with self.assertRaises(EnvProtocolError):
                env.step(np.zeros(len(ACTION_NVEC), dtype=np.int64))
        finally:
            env.close()


class StepFailureTest(unittest.TestCase):
    def _assert_faulted(self, env: MinecraftEnv) -> None:
        self.assertTrue(env.faulted)
        with self.assertRaises(EnvFaultedError):
            env.step(np.zeros(len(ACTION_NVEC), dtype=np.int64))
        with self.assertRaises(EnvFaultedError):
            env.reset(seed=1)
        with self.assertRaises(EnvFaultedError):
            env.check_health()

    def test_timeout_faults_no_retry_and_stop_attempted(self) -> None:
        bridge = FakeBridge()
        env = bridge.make_env()
        try:
            env.reset(seed=1)
            bridge.step_queue.append("timeout")
            step_calls_before = bridge.step_calls
            with self.assertRaises(EnvTransportError):
                env.step(np.zeros(len(ACTION_NVEC), dtype=np.int64))
            self.assertEqual(bridge.step_calls, step_calls_before + 1)
            self.assertEqual(bridge.stop_calls, 1)
            self.assertIsNone(env.last_stop_error)
            self._assert_faulted(env)
        finally:
            env.close()

    def test_stop_failure_is_recorded(self) -> None:
        bridge = FakeBridge()
        bridge.stop_status = 500
        env = bridge.make_env()
        try:
            env.reset(seed=1)
            bridge.step_queue.append("timeout")
            with self.assertRaises(EnvTransportError):
                env.step(np.zeros(len(ACTION_NVEC), dtype=np.int64))
            self.assertEqual(bridge.stop_calls, 1)
            self.assertIsNotNone(env.last_stop_error)
        finally:
            env.close()

    def test_http_error_on_step_faults(self) -> None:
        bridge = FakeBridge()
        env = bridge.make_env()
        try:
            env.reset(seed=1)
            bridge.step_queue.append("500")
            with self.assertRaises(EnvTransportError):
                env.step(np.zeros(len(ACTION_NVEC), dtype=np.int64))
            self.assertEqual(bridge.stop_calls, 1)
            self._assert_faulted(env)
        finally:
            env.close()

    def test_invalid_step_payloads_fault_with_protocol_error(self) -> None:
        for marker in ("bad_flags", "bool_reward", "bad_step_id", "bad_obs"):
            with self.subTest(marker=marker):
                bridge = FakeBridge()
                env = bridge.make_env()
                try:
                    env.reset(seed=1)
                    bridge.step_queue.append(marker)
                    with self.assertRaises(EnvProtocolError):
                        env.step(np.zeros(len(ACTION_NVEC), dtype=np.int64))
                    self.assertEqual(bridge.stop_calls, 1)
                    self._assert_faulted(env)
                finally:
                    env.close()

    def test_409_conflict_surfaced_without_fault(self) -> None:
        bridge = FakeBridge(terminal_at=2)
        env = bridge.make_env()
        try:
            env.reset(seed=1)
            bridge.step_queue.append("409")
            with self.assertRaises(EnvConflictError):
                env.step(np.zeros(len(ACTION_NVEC), dtype=np.int64))
            self.assertFalse(env.faulted)
            # The legal episode remains intact and the next valid step works.
            _, _, terminated, _, info = env.step(np.zeros(len(ACTION_NVEC), dtype=np.int64))
            self.assertFalse(terminated)
            self.assertEqual(info["stepId"], 1)
            self.assertEqual(bridge.stop_calls, 0)
        finally:
            env.close()


class HealthTest(unittest.TestCase):
    def _env_with_health(self, mutate) -> tuple[FakeBridge, MinecraftEnv]:
        bridge = FakeBridge()
        health = valid_health()
        mutate(health)
        bridge.health = health
        return bridge, bridge.make_env()

    def test_valid_health_parsed(self) -> None:
        bridge = FakeBridge()
        env = bridge.make_env()
        try:
            health = env.check_health()
            for key in (
                "protocolVersion",
                "ready",
                "fullReady",
                "observationSize",
                "actionNvec",
                "actionTicks",
                "actionTickMode",
                "featureNames",
                "ownerActive",
                "server",
                "isolated",
                "reason",
            ):
                self.assertIn(key, health)
            self.assertEqual(health["protocolVersion"], "mc-rl-v2")
            self.assertEqual(health["actionNvec"], [3, 3, 5, 3, 2, 2, 2, 2])
        finally:
            env.close()

    def test_protocol_fields_and_ready_are_strict(self) -> None:
        mutations = [
            ("missing_key", lambda h: h.pop("reason")),
            ("protocol", lambda h: h.__setitem__("protocolVersion", "v0")),
            ("obs_size", lambda h: h.__setitem__("observationSize", 31)),
            ("nvec", lambda h: h.__setitem__("actionNvec", [3, 3, 5, 3, 2])),
            ("ticks", lambda h: h.__setitem__("actionTicks", 5)),
            ("ready_false", lambda h: h.__setitem__("ready", False)),
            ("ready_not_bool", lambda h: h.__setitem__("ready", 1)),
        ]
        for name, mutate in mutations:
            with self.subTest(case=name):
                _, env = self._env_with_health(mutate)
                try:
                    expected = EnvNotReadyError if name == "ready_false" else EnvProtocolError
                    with self.assertRaises(expected):
                        env.check_health()
                finally:
                    env.close()

    def test_feature_names_only_strict_on_request(self) -> None:
        bridge, env = self._env_with_health(
            lambda h: h.__setitem__("featureNames", list(reversed(valid_health()["featureNames"])))
        )
        try:
            env.check_health()
            with self.assertRaises(EnvProtocolError):
                env.check_health(strict_features=True)
        finally:
            env.close()

    def test_unready_503_is_not_treated_as_ready(self) -> None:
        bridge = FakeBridge()
        env = bridge.make_env()
        bridge.health = dict(valid_health(), ready=False, fullReady=False, reason="booting")
        try:
            with self.assertRaises(EnvNotReadyError):
                env.check_health()
        finally:
            env.close()


class LifecycleTest(unittest.TestCase):
    def test_close_is_best_effort_and_idempotent(self) -> None:
        bridge = FakeBridge()
        env = bridge.make_env()
        env.close()
        self.assertEqual(bridge.stop_calls, 1)
        env.close()
        self.assertEqual(bridge.stop_calls, 1)
        with self.assertRaises(EnvClosedError):
            env.reset(seed=1)

    def test_close_after_reset_sends_stop(self) -> None:
        bridge = FakeBridge()
        env = bridge.make_env()
        env.reset(seed=1)
        env.close()
        self.assertEqual(bridge.stop_calls, 1)
        self.assertEqual(bridge.paths()[-1], "/stop")

    def test_close_does_not_raise_when_stop_fails(self) -> None:
        bridge = FakeBridge()
        bridge.stop_status = 500
        env = bridge.make_env()
        env.reset(seed=1)
        env.close()  # must not raise


if __name__ == "__main__":
    unittest.main()
