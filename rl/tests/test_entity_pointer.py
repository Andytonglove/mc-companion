import numpy as np
import torch

from mc_rl.entity_pointer import (
    K_ENTITIES, OBS_SIZE, EntityPointerPolicy, masks_from_slot, obs_to_tokens
)


def make_obs(n=4, allies=(2,), present=(0, 1, 2)):
    obs = np.zeros(OBS_SIZE, dtype=np.float32)
    obs[0] = 20.0
    p = 7
    for i in range(n):
        slot = 7 + i * 23
        if i in present:
            obs[slot + 0] = 1.0
            obs[slot + 2] = 1.0 if i in allies else 0.0
            obs[slot + 8] = 2.0 + i
            obs[slot + 18] = 20.0
    obs[7 + 4 * 23 + 0] = 2
    obs[7 + 4 * 23 + 1] = 1
    return obs


def test_obs_to_tokens_shape():
    obs = make_obs()
    self_vec, slot, team, types = obs_to_tokens(obs)
    assert self_vec.shape == (7,)
    assert slot.shape == (K_ENTITIES, 23)
    assert team.shape == (3,)
    assert types.shape == (K_ENTITIES, 58)


def test_masks_exclude_missing_and_allies():
    obs = make_obs()
    _, slot, _, _ = obs_to_tokens(obs)
    valid = masks_from_slot(slot)
    target = masks_from_slot(slot, target_only=True)
    assert valid.tolist() == [True, True, True, False]
    assert target.tolist() == [True, True, False, False]


def test_policy_shapes_and_masking():
    torch.manual_seed(0)
    policy = EntityPointerPolicy(hidden=32, heads=4)
    obs = torch.from_numpy(np.stack([make_obs(), make_obs()]))
    out = policy.forward_obs(obs)
    assert out.target_logits.shape == (2, K_ENTITIES + 1)
    assert out.value.shape == (2, 1)
    # entity 3 absent, entity 2 ally -> both masked
    assert torch.all(out.target_logits[:, 3] < -1e8)   # ally
    assert torch.all(out.target_logits[:, 4] < -1e8)   # absent
    assert not torch.isnan(out.target_logits).any()


def test_act_returns_8_heads():
    policy = EntityPointerPolicy(hidden=32, heads=4)
    action, logp, value = policy.act(torch.from_numpy(make_obs()))
    assert action.shape == (8,)
    assert action[0].item() in (0, 1)  # ally 2 / absent 3 are masked
    assert logp.shape == ()
    assert value.shape == ()


def test_gradient_flows():
    policy = EntityPointerPolicy(hidden=32, heads=4)
    obs = torch.from_numpy(make_obs()).unsqueeze(0)
    out = policy.forward_obs(obs)
    loss = out.target_logits.sum() + out.value.sum() + sum(l.sum() for l in out.action_logits)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.parameters())


def test_recurrent_pointer_shapes_and_memory():
    from mc_rl.entity_pointer import RecurrentEntityPointerPolicy
    torch.manual_seed(0)
    policy = RecurrentEntityPointerPolicy(hidden=32, heads=4)
    obs = torch.from_numpy(make_obs()).unsqueeze(0)
    out1 = policy.forward_obs(obs)
    out2 = policy.forward_obs(obs, hidden=out1.hidden)
    assert out1.target_logits.shape == (1, K_ENTITIES + 1)
    assert out1.hidden[0].shape == (1, 32)
    assert not torch.allclose(out1.hidden[0], out2.hidden[0])
    action, logp, value, hidden = policy.act(obs[0], hidden=out1.hidden)
    assert action.shape == (8,)
    assert hidden[0].shape == (1, 32)


def test_flat_recurrent_577_target8():
    from mc_rl.entity_pointer import FlatRecurrentPointerPolicy
    policy = FlatRecurrentPointerPolicy(hidden=32, heads=4, obs_size=577, target_n=8)
    obs = torch.zeros(577)
    action, logp, value, hidden = policy.act(obs, max_entities=7)
    assert action.shape == (8,)
    assert int(action[0]) < 8
    assert hidden[0].shape == (1, 32)


def test_routed_agent_route():
    from mc_rl.routed_nvn import RoutedAgent
    assert RoutedAgent.route({'A': 1, 'B': 1}) == 'flat'
    assert RoutedAgent.route({'A': 1, 'B': 2}) == 'pointer'
    assert RoutedAgent.route({'A': 2, 'B': 2}) == 'flat'
    assert RoutedAgent.route({'A': 2, 'B': 3}) == 'flat'


def test_curriculum_gate_and_args():
    from mc_rl.curriculum import DEFAULT_1V2_STAGES, should_promote, stage_by_name
    assert should_promote(16, 20, 0.8)
    assert not should_promote(15, 20, 0.8)
    stage = stage_by_name('1v2_b12', DEFAULT_1V2_STAGES)
    args = stage.ppo_args('init.pt', 'out', steps=512, eval_episodes=50)
    assert '--a-size' in args and '1' in args
    assert '--b-hp' in args and '12' in args
    assert '--eval-episodes' in args and '50' in args
    assert '--b-behavior' in args and 'standard' in args
    assert '--b-gear' in args and 'default' in args
    assert '--distance' in args and '3.5' in args
    from mc_rl.curriculum import FROM_SCRATCH_STAGES
    assert FROM_SCRATCH_STAGES[0].b_behavior == 'passive'
    assert FROM_SCRATCH_STAGES[0].b_gear == 'none'
    assert FROM_SCRATCH_STAGES[0].distance == 5.0


def test_pfsp_pool_prioritizes_weak_opponent():
    from mc_rl.opponent_pool import PFSPPool, STANDARD_POOL
    pool = PFSPPool(STANDARD_POOL, alpha=1.0, eps=0.01)
    weak = STANDARD_POOL[0]
    strong = STANDARD_POOL[1]
    for _ in range(10):
        pool.update(weak, True)   # learner wins -> low weight
    for _ in range(10):
        pool.update(strong, False)  # learner loses -> high weight
    p = pool.probabilities()
    assert p[STANDARD_POOL.index(strong)] > p[STANDARD_POOL.index(weak)]
    assert abs(float(p.sum()) - 1.0) < 1e-6
    opts = STANDARD_POOL[0].options()
    assert opts['sizes'] == {'A': 1, 'B': 2}
    assert opts['healths'] == {'B1': 12, 'B2': 12}


def test_pfsp_probability_floor_prevents_collapse():
    from mc_rl.opponent_pool import PFSPPool, STANDARD_POOL
    pool = PFSPPool(STANDARD_POOL, alpha=1.0, eps=0.01, floor=0.15)
    for _ in range(20):
        pool.update(STANDARD_POOL[0], True)  # learner dominates standard
    p = pool.probabilities()
    assert p.max() < 0.80
    assert (p >= 0.10).all()


def make_v2_obs():
    from mc_rl.entity_pointer import V2_OBS_SIZE
    obs = np.zeros(V2_OBS_SIZE, dtype=np.float32)
    obs[0] = 20.0
    # first entity slot present, target
    obs[7 + 0] = 1.0
    obs[7 + 8] = 2.0
    obs[7 + 18] = 20.0
    # gear block starts after self + slots + team + types
    gear_start = 7 + 7 * 23 + 3 + 7 * 58
    obs[gear_start + 0] = 1.0       # weapon tier 0
    obs[gear_start + 5 + 0] = 1.0   # armor tier 0
    return obs


def test_obs_v2_shape_and_model():
    from mc_rl.entity_pointer import V2_OBS_SIZE, obs_to_tokens_v2, RecurrentEntityPointerPolicy
    obs = make_v2_obs()
    assert obs.shape == (V2_OBS_SIZE,)
    self_vec, slot, team, types, equip, special = obs_to_tokens_v2(obs, max_entities=7)
    assert self_vec.shape == (7,)
    assert slot.shape == (7, 23)
    assert types.shape == (7, 58)
    assert equip.shape == (7, 12)
    assert special.shape == (7, 8)
    policy = RecurrentEntityPointerPolicy(hidden=32, heads=4, obs_v2=True)
    out = policy.forward_obs(obs, max_entities=7)
    assert out.target_logits.shape == (1, 8)
    action, _, _, _ = policy.act(obs, max_entities=7)
    assert action.shape == (8,)
