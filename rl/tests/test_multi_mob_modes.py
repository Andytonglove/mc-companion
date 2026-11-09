import numpy as np
from unittest.mock import patch

from mc_rl.multi_mob_env import MultiMobEnv
from mc_rl.multi_mob_modes import TARGET_LOCK_NVEC, TargetLockEnv
from mc_rl.multi_mob_oracle import oracle_action, oracle_slot


def test_oracle_skips_ally_dead_and_picks_low_hp():
    entities = [
        {"isAlly": True, "health": 20, "distance": 1.0, "bearing": 0.0},
        {"health": 20, "distance": 4.0, "bearing": 0.0},
        {"health": 4, "distance": 6.0, "bearing": 0.0},
        {"health": 0, "distance": 2.0, "bearing": 0.0},
    ]
    assert oracle_slot(entities) == 3


def test_oracle_actions_match_both_environments():
    entities = [{"health": 10, "distance": 2.0, "dy": 0.0, "bearing": 0.1, "threat": 1.0}]
    lock = oracle_action(entities, lock=True)
    micro = oracle_action(entities, lock=False)
    assert lock.shape == (8,)
    assert lock[0] == 1 and lock[3] == 1
    assert micro.shape == (10,)
    assert micro[0] == 1
    assert micro[3] == 5  # yaw head for +0.1 rad is +5 degrees
    assert micro[4] == 1  # neutral pitch
    assert micro[5] == 1


def test_target_lock_env_expands_to_full_nine_head_action():
    assert TARGET_LOCK_NVEC == (5, 3, 3, 2, 2, 2, 2, 3)
    env = object.__new__(TargetLockEnv)
    action = np.asarray([1, 1, 0, 1, 0, 0, 0, 0], dtype=np.int64)
    with patch.object(MultiMobEnv, 'step', return_value=('obs', 0.0, False, False, {})) as step:
        TargetLockEnv.step(env, action)
    sent = np.asarray(step.call_args.args[0])
    assert sent.tolist() == [1, 1, 0, 3, 1, 1, 0, 0, 0, 0]
