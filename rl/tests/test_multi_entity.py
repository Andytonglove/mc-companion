import numpy as np

from mc_rl.multi_entity import (
    K_ENTITIES, MULTI_OBS_SIZE, MULTI_ACTION_NVEC, SELF_SIZE,
    build_multi_obs, target_mask, split_multi_action,
)

def test_multi_entity_obs_shape_and_order():
    ents = [
        {"id": 1, "name": "zombie", "distance": 2.0, "dx": 1, "dz": 1, "dy": 0.2, "isPlayer": False},
        {"id": 2, "name": "player", "distance": 5.0, "dx": 3, "dz": 4, "dy": 0.5, "isPlayer": True, "health": 12},
    ]
    obs = build_multi_obs([1.0] * 40, ents, self_yaw=0.0, current_target_id=2)
    assert obs.shape == (MULTI_OBS_SIZE,)
    assert np.isfinite(obs).all()
    # first slot is zombie, second is player, remaining slots empty
    assert target_mask(ents).tolist() == [1, 1, 1, 0, 0]
    assert obs[SELF_SIZE + 0] == 1.0  # present
    assert obs[SELF_SIZE + 1] == 0.0  # zombie is not player
    assert obs[SELF_SIZE + 3] == 1.0  # isTarget defaults to True for bridge entities
    # self_yaw is part of the self block (health, x, z, self_yaw, ...)
    assert obs[3] == 0.0

def test_slot_bearing_range_and_current_target():
    ents = [{"id": 7, "name": "zombie", "distance": 1.4, "dx": 1.4, "dz": 0.0, "dy": 0.0, "health": 20}]
    obs = build_multi_obs([0.0] * 40, ents, self_yaw=0.0, current_target_id=7)
    base = SELF_SIZE
    sin_bearing = obs[base + 12]
    cos_bearing = obs[base + 13]
    assert sin_bearing < -0.99  # entity is to the left (bearing -pi/2)
    assert abs(cos_bearing) < 0.02
    assert obs[base + 19] == 1.0  # in attack range
    assert obs[base + 20] == 1.0  # visible defaults to true
    assert obs[base + 21] == 1.0  # current target

def test_target_mask_drops_dead_and_ally_slots():
    ents = [
        {"id": 1, "name": "zombie", "distance": 2.0, "dx": 1, "dz": 1, "dy": 0.0, "health": 0},
        {"id": 2, "name": "zombie", "distance": 2.0, "dx": 1, "dz": 1, "dy": 0.0, "health": 20},
        {"id": 3, "name": "player", "distance": 2.0, "dx": 1, "dz": 1, "dy": 0.0, "isAlly": True, "health": 20},
    ]
    assert target_mask(ents).tolist() == [1, 0, 1, 0, 0]

def test_multi_entity_target_head():
    assert MULTI_ACTION_NVEC[0] == K_ENTITIES + 1
    target, action9 = split_multi_action([2, 1, 0, 3, 1, 1, 0, 0, 0, 0])
    assert target == 2
    assert action9.shape == (9,)

def test_entity_tracker_damage_kill():
    from mc_rl.multi_entity import EntityTracker
    t = EntityTracker()
    t.update([{"id": 7, "health": 20.0}])
    dmg, kills, gone = t.update([{"id": 7, "health": 12.0}])
    assert dmg == {7: 8.0} and kills == [] and gone == []
    dmg, kills, gone = t.update([])
    assert 7 in gone
