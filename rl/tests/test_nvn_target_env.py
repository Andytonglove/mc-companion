"""Offline tests for the dynamic-roster NvN env (fake TCP bridge, no server)."""
import json
import math
import socket
import threading

import numpy as np
import pytest

from mc_rl.entity_pointer import (
    NON_TARGET_NVEC,
    EntityPointerPolicy,
    masks_from_slot,
    obs_to_tokens,
)
from mc_rl.multi_entity import (
    EQUIPMENT_SIZE, SPECIAL_SIZE, SELF_SIZE, SLOT_SIZE, TEAM_SIZE, build_multi_obs,
)
from mc_rl.nvn_target_env import (
    ACTION_NVEC,
    MAX_ENTITIES,
    OBS_SIZE,
    TYPE_SIZE,
    NvnTargetEnv,
    build_nvn_obs,
    team_reward,
)

EMPTY = {
    "present": False, "id": None, "kind": "player", "name": "", "isPlayer": False,
    "isAlly": False, "isTarget": False, "x": 0.0, "y": 0.0, "z": 0.0,
    "dx": 0.0, "dy": 0.0, "dz": 0.0, "distance": 16.0, "vx": 0.0, "vy": 0.0, "vz": 0.0,
    "height": 1.8, "health": 0.0, "visible": 0, "threat": 0,
}


def raw_obs() -> list[float]:
    raw = [0.0] * 40
    raw[0] = 1.0
    raw[5] = 0.1
    raw[8] = 1.0
    raw[12] = 1.0
    raw[18] = 0.8
    return raw


def make_entity(name, *, entity_id, ally=False, health=20.0, present=True, x=2.0, z=0.0):
    distance = math.hypot(x, z)
    return {
        "present": present, "id": entity_id if present else None, "kind": "player",
        "name": name, "isPlayer": True, "isAlly": ally, "isTarget": not ally,
        "x": x, "y": 0.0, "z": z, "dx": x, "dy": 0.0, "dz": z, "distance": distance,
        "vx": 0.0, "vy": 0.0, "vz": 0.0, "height": 1.8,
        "health": health if present else 0.0, "visible": 1, "threat": 0 if ally else 1,
    }


def scene(sizes, dead=()):
    """A1's seven fixed slots: enemies, then allies, then padding."""
    slots = []
    entity_id = 100
    for index in range(1, sizes["B"] + 1):
        entity_id += 1
        key = f"B{index}"
        is_dead = key in dead
        slots.append(make_entity(f"Nvn{key}0", entity_id=entity_id, present=not is_dead,
                                 health=0.0 if is_dead else 20.0, x=2.0 + index, z=0.0))
    for index in range(2, sizes["A"] + 1):
        entity_id += 1
        slots.append(make_entity(f"NvnA{index}0", entity_id=entity_id, ally=True,
                                 x=0.0, z=-2.0 - index))
    while len(slots) < MAX_ENTITIES:
        slots.append(dict(EMPTY))
    mask = [1] + [1 if (entity["present"] and not entity["isAlly"]) else 0 for entity in slots]
    return slots, mask


def roster_info(sizes):
    return {
        "A": [f"A{index}" for index in range(1, sizes["A"] + 1)],
        "B": [f"B{index}" for index in range(1, sizes["B"] + 1)],
        "learner": "A1",
        "controllers": {
            **{f"A{index}": ("learner" if index == 1 else "scripted") for index in range(1, sizes["A"] + 1)},
            **{f"B{index}": "scripted" for index in range(1, sizes["B"] + 1)},
        },
    }


class FakeNvnBridge:
    """One-connection TCP bridge returning a roster-shaped scene."""

    def __init__(self, step_reward=1.5, step_done=False):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(1)
        self.port = self.sock.getsockname()[1]
        self.requests = []
        self.step_reward = step_reward
        self.step_done = step_done
        self.sizes = {"A": 2, "B": 2}
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _reset_response(self):
        entities, mask = scene(self.sizes)
        team_hp = {
            **{f"A{index}": 20.0 for index in range(1, self.sizes["A"] + 1)},
            **{f"B{index}": 20.0 for index in range(1, self.sizes["B"] + 1)},
        }
        return {
            "obs": raw_obs(), "entities": entities, "targetMask": mask,
            "selfYaw": 0.25, "selfPitch": 0.0,
            "info": {
                "step": 0, "maxSteps": 240, "sizes": dict(self.sizes),
                "roster": roster_info(self.sizes), "teamHP": team_hp,
                "teamHPTotal": {
                    "A": 20.0 * self.sizes["A"],
                    "B": 20.0 * self.sizes["B"],
                },
                "targetMask": mask, "teacherAction": [1, 1, 0, 1, 0, 0, 0, 0],
            },
        }

    def _step_response(self):
        dead = ("B2",) if self.sizes["B"] >= 2 else ()
        entities, mask = scene(self.sizes, dead=dead)
        team_hp = {
            **{f"A{index}": (18.0 if index == 1 else 14.0) for index in range(1, self.sizes["A"] + 1)},
            **{
                f"B{index}": (0.0 if f"B{index}" in dead else 12.0)
                for index in range(1, self.sizes["B"] + 1)
            },
        }
        return {
            "obs": raw_obs(), "entities": entities, "targetMask": mask,
            "selfYaw": 0.25, "selfPitch": 0.0, "reward": self.step_reward,
            "done": self.step_done,
            "info": {
                "step": 1, "maxSteps": 240, "sizes": dict(self.sizes),
                "roster": roster_info(self.sizes), "teamHP": team_hp,
                "teamHPTotal": {
                    "A": float(sum(team_hp[f"A{i}"] for i in range(1, self.sizes["A"] + 1))),
                    "B": float(sum(team_hp[f"B{i}"] for i in range(1, self.sizes["B"] + 1))),
                },
                "damageEnemies": 8.0, "damageSelf": 2.0, "damageAlly": 6.0,
                "won": False, "lost": False, "targetMask": mask,
                "teacherAction": [1, 1, 0, 1, 0, 0, 0, 0],
            },
        }

    def _response(self, request):
        if request.get("cmd") == "reset":
            sizes = (request.get("options") or {}).get("sizes")
            if isinstance(sizes, dict):
                self.sizes = {"A": int(sizes.get("A", 2)), "B": int(sizes.get("B", 2))}
            return self._reset_response()
        return self._step_response()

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


def test_577_obs_action_space_and_learner_mask():
    bridge = FakeNvnBridge()
    env = NvnTargetEnv(port=bridge.port, sizes={"A": 2, "B": 3})
    try:
        obs, info = env.reset()
        assert OBS_SIZE == 577
        assert obs.shape == (OBS_SIZE,)
        assert env.observation_space.shape == (577,)
        assert list(env.action_space.nvec) == [8, 3, 3, 2, 2, 2, 2, 3]
        assert list(ACTION_NVEC) == [8, 3, 3, 2, 2, 2, 2, 3]
        # 2v3 A1 slots: B1, B2, B3, A2, then three padding slots.
        assert env.action_masks().tolist() == [1, 1, 1, 1, 0, 0, 0, 0]
        assert info["sizes"] == {"A": 2, "B": 3}
        assert env.roster == roster_info({"A": 2, "B": 3})
        assert env.team_hp_total == {"A": 40.0, "B": 60.0}
        # Reset forwards the requested sizes to the bridge.
        request = bridge.requests[0]
        assert request["cmd"] == "reset"
        assert request["options"]["sizes"] == {"A": 2, "B": 3}
    finally:
        env.close()


@pytest.mark.parametrize(
    "sizes,expected_mask",
    [
        ({"A": 1, "B": 1}, [1, 1, 0, 0, 0, 0, 0, 0]),
        ({"A": 1, "B": 2}, [1, 1, 1, 0, 0, 0, 0, 0]),
        ({"A": 2, "B": 2}, [1, 1, 1, 0, 0, 0, 0, 0]),
        ({"A": 2, "B": 3}, [1, 1, 1, 1, 0, 0, 0, 0]),
        ({"A": 3, "B": 3}, [1, 1, 1, 1, 0, 0, 0, 0]),
        ({"A": 4, "B": 4}, [1, 1, 1, 1, 1, 0, 0, 0]),
    ],
)
def test_reset_shapes_for_1v1_to_4v4(sizes, expected_mask):
    bridge = FakeNvnBridge()
    env = NvnTargetEnv(port=bridge.port)
    try:
        obs, info = env.reset(options={"sizes": sizes})
        assert obs.shape == (577,)
        assert env.action_masks().tolist() == expected_mask
        entities = info["roster"]
        assert info["sizes"] == sizes
        assert entities["A"][0] == "A1" and entities["learner"] == "A1"
        entity_count = sizes["A"] + sizes["B"] - 1
        slot_offset = SELF_SIZE
        for index in range(MAX_ENTITIES):
            slot = obs[slot_offset + index * SLOT_SIZE:slot_offset + (index + 1) * SLOT_SIZE]
            if index < sizes["B"]:
                assert slot[0] == 1.0  # enemy present
                assert slot[1] == 1.0  # isPlayer
                assert slot[2] == 0.0  # not ally
            elif index < entity_count:
                assert slot[0] == 1.0
                assert slot[2] == 1.0  # ally flagged
            else:
                assert not slot.any()  # padding is all zeros
    finally:
        env.close()


def test_team_block_and_type_block_layout():
    entities = scene({"A": 2, "B": 3})[0]
    obs = build_nvn_obs(raw_obs(), entities, self_yaw=0.25)
    base_size = SELF_SIZE + MAX_ENTITIES * SLOT_SIZE + TEAM_SIZE
    allies = [entity["name"] for entity in entities if entity["isAlly"]]
    expected_base = build_multi_obs(
        np.asarray(raw_obs(), dtype=np.float32), entities,
        max_entities=7, allies=allies, self_yaw=0.25,
    )
    assert base_size == 171
    assert np.array_equal(obs[:base_size], expected_base)
    assert obs.shape == (577,)
    # Type vectors: present slots carry an archetype, padding stays zero.
    assert obs.shape[0] - base_size == MAX_ENTITIES * TYPE_SIZE
    types = obs[base_size:].reshape(MAX_ENTITIES, TYPE_SIZE)
    assert np.abs(types[0]).sum() > 0  # B1 present
    assert np.abs(types[3]).sum() > 0  # A2 present
    assert not types[4].any()           # padding
    assert not types[6].any()
    # Slot type flags use kind, so player slots are "other" class, not zombie.
    slot0 = obs[SELF_SIZE:SELF_SIZE + SLOT_SIZE]
    assert slot0[4] == 0.0 and slot0[5] == 0.0 and slot0[6] == 0.0
    assert slot0[7] == 1.0  # typeOther for a player entity
    # Bots must encode as "player", not the fallback "other"/"cow".
    from mc_rl.entity_archetypes import CLASS_INDEX, CLASS_SIZE
    for idx in (0, 3):
        assert int(types[idx][:CLASS_SIZE].argmax()) == CLASS_INDEX["player"]


def test_step_masks_dead_enemy_and_ally_slots():
    bridge = FakeNvnBridge()
    env = NvnTargetEnv(port=bridge.port)
    try:
        env.reset(options={"sizes": {"A": 2, "B": 3}})
        action = [1, 2, 1, 1, 0, 0, 1, 0]
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (577,)
        # B2 died during this step -> its slot is masked out.
        assert env.action_masks().tolist() == [1, 1, 0, 1, 0, 0, 0, 0]
        slot_offset = SELF_SIZE + 1 * SLOT_SIZE  # B2 is A1 slot index 1
        assert not obs[slot_offset:slot_offset + SLOT_SIZE].any()
        # A2 (slot index 3) is present + ally-flagged and always target-masked.
        ally_slot = obs[SELF_SIZE + 3 * SLOT_SIZE:SELF_SIZE + 4 * SLOT_SIZE]
        assert ally_slot[0] == 1.0 and ally_slot[2] == 1.0
        assert env.action_masks()[4] == 0
        assert reward == pytest.approx(1.5)
        assert terminated is False and truncated is False
        assert env.team_hp["B2"] == 0.0
        assert env.team_hp_total["A"] == pytest.approx(32.0)
        step_request = [request for request in bridge.requests if request.get("cmd") == "step"][-1]
        assert step_request["action"] == action
    finally:
        env.close()


def test_reward_helper_matches_bridge_formula():
    assert team_reward({"damageEnemies": 4, "damageSelf": 2, "damageAlly": 1}) == pytest.approx(4 - 1.8 - 0.01)
    assert team_reward({"won": True}) == pytest.approx(9.99)
    assert team_reward({"lost": True}) == pytest.approx(-5.01)


def test_step_after_done_raises_and_bad_action_length():
    bridge = FakeNvnBridge(step_done=True)
    env = NvnTargetEnv(port=bridge.port)
    try:
        env.reset(options={"sizes": {"A": 1, "B": 1}})
        with pytest.raises(ValueError):
            env.step([0, 0, 0, 0, 0, 0, 0])  # 7 heads, expected 8
        env.step([0, 0, 0, 0, 0, 0, 0, 0])
        with pytest.raises(RuntimeError):
            env.step([0, 0, 0, 0, 0, 0, 0, 0])
    finally:
        env.close()


def test_entity_pointer_consumes_577_obs():
    """The 577 layout splits into max_entities=7 tokens for pointer attention."""
    bridge = FakeNvnBridge()
    env = NvnTargetEnv(port=bridge.port)
    try:
        obs, _ = env.reset(options={"sizes": {"A": 2, "B": 3}})
        self_vec, slot, team, types = obs_to_tokens(
            np.asarray(obs, dtype=np.float32), max_entities=7
        )
        assert tuple(self_vec.shape) == (7,)
        assert tuple(slot.shape) == (7, SLOT_SIZE)
        assert tuple(team.shape) == (3,)
        assert tuple(types.shape) == (7, TYPE_SIZE)

        model = EntityPointerPolicy(hidden=32, heads=4)
        out = model.forward_obs(np.asarray(obs, dtype=np.float32), max_entities=7)
        assert tuple(out.target_logits.shape) == (1, 8)
        assert [int(logits.shape[-1]) for logits in out.action_logits] == list(NON_TARGET_NVEC)
        assert tuple(out.value.shape) == (1, 1)
        assert tuple(out.entity_tokens.shape) == (1, 7, 32)

        # Pointer target mask === env mask (1..7) with the leading no-target bit.
        pointer_mask = masks_from_slot(obs_to_tokens(obs, max_entities=7)[1], target_only=True)
        assert pointer_mask.tolist() == [True, True, True, False, False, False, False]
        assert env.action_masks()[1:].tolist() == [1, 1, 1, 0, 0, 0, 0]
    finally:
        env.close()


def test_obs_v2_size_and_equipment_block():
    from mc_rl.nvn_target_env import V2_OBS_SIZE
    entities = scene({"A": 2, "B": 2})[0]
    obs = build_nvn_obs(raw_obs(), entities, self_yaw=0.25, obs_v2=True)
    assert obs.shape == (V2_OBS_SIZE,)
    assert V2_OBS_SIZE == 717
    base_size = SELF_SIZE + MAX_ENTITIES * SLOT_SIZE + TEAM_SIZE
    type_size = MAX_ENTITIES * TYPE_SIZE
    gear_size = MAX_ENTITIES * EQUIPMENT_SIZE
    gear = obs[base_size + type_size:base_size + type_size + gear_size].reshape(MAX_ENTITIES, EQUIPMENT_SIZE)
    special = obs[base_size + type_size + gear_size:].reshape(MAX_ENTITIES, SPECIAL_SIZE)
    assert gear.shape == (MAX_ENTITIES, EQUIPMENT_SIZE)
    assert special.shape == (MAX_ENTITIES, SPECIAL_SIZE)
    assert gear[0].sum() > 0  # B1 present
    assert special[0].sum() > 0
