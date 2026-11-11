"""Offline tests for the 2v2 N-bot env (fake TCP bridge, no server)."""
import json
import socket
import threading

import numpy as np
import pytest

from mc_rl.multi_entity import SELF_SIZE, SLOT_SIZE, build_multi_obs, target_mask
from mc_rl.nbot_target_env import ACTION_NVEC, OBS_SIZE, NbotTargetEnv, _typed_obs, team_reward

B1 = {
    "present": True, "id": 101, "kind": "player", "name": "NbotB10", "isPlayer": True,
    "isAlly": False, "isTarget": True, "x": 2.0, "y": 0.0, "z": 0.0,
    "dx": 2.0, "dy": 0.0, "dz": 0.0, "distance": 2.0, "vx": 0.0, "vy": 0.0, "vz": 0.0,
    "height": 1.8, "health": 20.0, "visible": 1, "threat": 1,
}
B2 = {
    **B1, "id": 102, "name": "NbotB20", "x": 0.0, "z": 4.0, "dx": 0.0, "dz": 4.0,
    "distance": 4.0, "health": 12.0, "visible": 0,
}
A2 = {
    **B1, "id": 103, "name": "NbotA20", "isAlly": True, "isTarget": False,
    "x": 0.0, "z": -3.0, "dx": 0.0, "dz": -3.0, "distance": 3.0, "health": 20.0, "threat": 0,
}
EMPTY = {
    "present": False, "id": None, "kind": "player", "name": "", "isPlayer": False,
    "isAlly": False, "isTarget": False, "x": 0.0, "y": 0.0, "z": 0.0,
    "dx": 0.0, "dy": 0.0, "dz": 0.0, "distance": 16.0, "vx": 0.0, "vy": 0.0, "vz": 0.0,
    "height": 1.8, "health": 0.0, "visible": 0, "threat": 0,
}
ENTITIES = [B1, B2, A2, EMPTY]

RESET_INFO = {
    "step": 0,
    "selfHealth": 20.0,
    "teamHP": {"A1": 20.0, "A2": 20.0, "B1": 20.0, "B2": 20.0},
    "teamHPTotal": {"A": 40.0, "B": 40.0},
    "targetMask": [1, 1, 1, 0, 0],
}
STEP_INFO = {
    "step": 1,
    "selfHealth": 18.0,
    "teamHP": {"A1": 18.0, "A2": 14.0, "B1": 20.0, "B2": 12.0},
    "teamHPTotal": {"A": 32.0, "B": 32.0},
    "damageEnemies": 0.0,
    "damageSelf": 2.0,
    "damageAlly": 6.0,
    "won": False,
    "lost": False,
    "targetMask": [1, 1, 0, 0, 0],
}


class FakeNbotBridge:
    """One-connection TCP bridge returning a fixed 2v2 episode."""

    def __init__(self, step_reward=1.5, step_done=False):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(1)
        self.port = self.sock.getsockname()[1]
        self.requests = []
        self.step_reward = step_reward
        self.step_done = step_done
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _response(self, request):
        if request.get("cmd") == "reset":
            return {
                "obs": [0.0] * 40, "entities": ENTITIES, "targetMask": [1, 1, 1, 0, 0],
                "selfYaw": 0.25, "selfPitch": 0.0, "info": RESET_INFO,
            }
        return {
            "obs": [0.0] * 40, "entities": ENTITIES, "targetMask": [1, 1, 0, 0, 0],
            "selfYaw": 0.25, "selfPitch": 0.0, "reward": self.step_reward,
            "done": self.step_done, "info": STEP_INFO,
        }

    def _run(self):
        connection, _ = self.sock.accept()
        stream = connection.makefile("rwb", buffering=0)
        while True:
            line = stream.readline()
            if not line:
                break
            request = json.loads(line)
            self.requests.append(request)
            if request.get("cmd") == "close":
                break
            stream.write((json.dumps(self._response(request)) + "\n").encode())
        connection.close()


def test_reset_obs_shape_action_space_and_masks():
    bridge = FakeNbotBridge()
    env = NbotTargetEnv(port=bridge.port)
    try:
        obs, info = env.reset()
        assert obs.shape == (OBS_SIZE,)
        assert OBS_SIZE == 334
        assert env.observation_space.shape == (334,)
        assert list(env.action_space.nvec) == list(ACTION_NVEC)
        assert list(ACTION_NVEC) == [5, 3, 3, 2, 2, 2, 2, 3]
        assert env.action_masks().tolist() == [1, 1, 1, 0, 0]
        assert info["teamHP"]["B1"] == 20.0

        # Slot 0..3 = B1, B2, A2, empty.
        slot0 = obs[SELF_SIZE:SELF_SIZE + SLOT_SIZE]
        slot2 = obs[SELF_SIZE + 2 * SLOT_SIZE:SELF_SIZE + 3 * SLOT_SIZE]
        slot3 = obs[SELF_SIZE + 3 * SLOT_SIZE:SELF_SIZE + 4 * SLOT_SIZE]
        assert slot0[0] == 1.0 and slot0[1] == 1.0 and slot0[2] == 0.0
        assert slot2[0] == 1.0 and slot2[1] == 1.0 and slot2[2] == 1.0  # ally flagged isAlly
        assert not slot3.any()  # empty slot is all zeros

        # Type vectors: present slots carry an archetype; the empty slot is zero.
        type_offset = OBS_SIZE - 4 * 58
        assert np.abs(obs[type_offset + 2 * 58:type_offset + 3 * 58]).sum() > 0  # A2 present
        assert not obs[type_offset + 3 * 58:type_offset + 4 * 58].any()  # empty slot
    finally:
        env.close()


def test_step_passes_8head_action_and_returns_team_reward():
    bridge = FakeNbotBridge(step_reward=1.5)
    env = NbotTargetEnv(port=bridge.port)
    try:
        env.reset()
        action = [1, 2, 1, 1, 0, 0, 1, 0]
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (334,)
        step_request = [request for request in bridge.requests if request.get("cmd") == "step"][-1]
        assert step_request["action"] == action
        assert reward == pytest.approx(1.5)
        assert terminated is False and truncated is False
        # Mask refresh after the step: only the living enemy stays selectable.
        assert env.action_masks().tolist() == [1, 1, 0, 0, 0]
        assert info["teamHPTotal"]["B"] == 32.0
        assert info["teamHP"]["B2"] == 12.0
    finally:
        env.close()


def test_recompute_reward_uses_bridge_info():
    bridge = FakeNbotBridge(step_reward=99.0)
    env = NbotTargetEnv(port=bridge.port, recompute_reward=True)
    try:
        env.reset()
        _, reward, _, _, info = env.step([0, 0, 0, 0, 0, 0, 0, 0])
        assert reward == pytest.approx(team_reward(info))
        assert reward == pytest.approx(-0.6 * 8.0 - 0.01)
    finally:
        env.close()


def test_step_after_done_raises():
    bridge = FakeNbotBridge(step_done=True)
    env = NbotTargetEnv(port=bridge.port)
    try:
        env.reset()
        env.step([0, 0, 0, 0, 0, 0, 0, 0])
        with pytest.raises(RuntimeError):
            env.step([0, 0, 0, 0, 0, 0, 0, 0])
    finally:
        env.close()


def test_typed_obs_matches_two_bot_target_env_for_present_slots():
    """The 334 encoding must stay identical to the warm-start env."""
    from mc_rl.two_bot_target_env import _typed_obs as two_bot_typed_obs

    raw = [0.5] * 40
    present_only = ENTITIES[:3]
    ours = _typed_obs(raw, present_only)
    theirs = two_bot_typed_obs(raw, present_only)
    assert ours.shape == theirs.shape == (334,)
    assert np.array_equal(ours, theirs)


def test_absent_slot_is_zero_and_target_masked():
    entities = [{**B1, "present": False, "health": 0.0}]
    obs = build_multi_obs([0.0] * 40, entities)
    assert not obs[SELF_SIZE:SELF_SIZE + SLOT_SIZE].any()
    assert target_mask(entities).tolist() == [1, 0, 0, 0, 0]


def test_team_reward_win_loss_terms():
    assert team_reward({"damageEnemies": 4, "damageSelf": 2, "damageAlly": 1}) == pytest.approx(4 - 1.8 - 0.01)
    assert team_reward({"won": True}) == pytest.approx(9.99)
    assert team_reward({"lost": True}) == pytest.approx(-5.01)
