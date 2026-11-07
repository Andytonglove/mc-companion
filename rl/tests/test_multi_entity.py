import numpy as np
from mc_rl.multi_entity import (
    K_ENTITIES, MULTI_OBS_SIZE, MULTI_ACTION_NVEC,
    build_multi_obs, target_mask, split_multi_action,
)

def test_multi_entity_obs_shape_and_order():
    ents = [
        {"name": "zombie", "distance": 2.0, "dx": 1, "dz": 1, "dy": 0.2, "isPlayer": False},
        {"name": "player", "distance": 5.0, "dx": 3, "dz": 4, "dy": 0.5, "isPlayer": True, "health": 12},
    ]
    obs = build_multi_obs([1.0] * 40, ents)
    assert obs.shape == (MULTI_OBS_SIZE,)
    assert np.isfinite(obs).all()
    # first slot is zombie, second is player, remaining slots empty
    assert target_mask(ents).tolist() == [1, 1, 1, 0, 0]
    assert obs[6 + 0] == 1.0  # present
    assert obs[6 + 1] == 0.0  # zombie is not player

def test_multi_entity_target_head():
    assert MULTI_ACTION_NVEC[0] == K_ENTITIES + 1
    target, action9 = split_multi_action([2, 1, 0, 3, 1, 1, 0, 0, 0, 0])
    assert target == 2
    assert action9.shape == (9,)
