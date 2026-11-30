"""Regression tests for P0 fixes: ego-centric obs invariance and MARL helpers."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from mc_rl.entity_pointer import RecurrentEntityPointerPolicy
from mc_rl.mappo import OpponentPool, build_multi_env_chunks, dual_gate_passes, sequence_chunks, symmetric_agent_rewards
from mc_rl.multi_entity import rotate_to_ego
from mc_rl.nvn_target_env import V2_OBS_SIZE, build_nvn_obs
from mc_rl.train_mappo_independent import (
    ANCHORED_HEAD_INDICES,
    ID1,
    TACTICAL_HEAD_INDICES,
    parse_ports,
    reset_tactical_heads,
    unroll_chunk,
)


def _scene_obs(side_sign: float, *, angle_offset: float = 0.0, ego_centric: bool = True) -> np.ndarray:
    """Build a 717-d obs for a rotated/side-swapped arena scene."""
    # Base scenario: self at (-3.5, -0.75), facing East (+x -> yaw = -pi/2),
    # enemy at (+3.5, +0.75), ally at (-3.5, +0.75).
    theta = (math.pi if side_sign > 0 else 0.0) + angle_offset
    cos_t, sin_t = math.cos(theta), math.sin(theta)

    def rot(x, z):
        # Standard rotation in (x, z) consistent with yaw += theta (CCW in (x, -z)):
        # forward(yaw) = (-sin(yaw), -cos(yaw))
        # Rotate vector by +theta in the same sense:
        return (x * cos_t + z * sin_t, -x * sin_t + z * cos_t)

    sx, sz = rot(-3.5, -0.75)
    ex, ez = rot(3.5, 0.75)
    ax, az = rot(-3.5, 0.75)
    evx, evz = rot(-0.25, 0.1)
    avx, avz = rot(0.15, -0.05)
    self_yaw = -math.pi / 2 + theta

    raw = [0.0] * 40
    raw[0] = 0.9                              # health
    raw[3] = 0.05                             # yaw_error (relative)
    raw[5] = sx / 12.0                        # world localX/12
    raw[6] = sz / 12.0                        # world z/12
    raw[7] = min(12 - abs(sx), 12 - abs(sz)) / 12.0  # wallDist (symmetric for 90/180 deg)
    raw[8] = 1.0                              # on_ground
    raw[12] = 0.75                            # attack_cooldown
    raw[23] = 0.8                             # remaining time fraction

    entities = [
        {
            "present": True, "id": 1, "kind": "player", "name": "Enemy1",
            "isPlayer": True, "isAlly": False, "isTarget": True,
            "dx": ex - sx, "dy": 0.0, "dz": ez - sz,
            "distance": math.hypot(ex - sx, ez - sz),
            "vx": evx, "vy": 0.0, "vz": evz,
            "height": 1.8, "health": 16.0, "visible": 1, "threat": 1,
            "weaponTier": 3, "armorTier": 1, "shield": 1,
            "aggroOnLearner": 1, "focusGroup": 0, "attackCooldown": 0.6,
        },
        {
            "present": True, "id": 2, "kind": "player", "name": "Ally2",
            "isPlayer": True, "isAlly": True, "isTarget": False,
            "dx": ax - sx, "dy": 0.0, "dz": az - sz,
            "distance": math.hypot(ax - sx, az - sz),
            "vx": avx, "vy": 0.0, "vz": avz,
            "height": 1.8, "health": 20.0, "visible": 1, "threat": 0,
            "weaponTier": 3, "armorTier": 0, "shield": 1,
            "aggroOnLearner": 0, "focusGroup": 1, "attackCooldown": 1.0,
        },
    ]
    return build_nvn_obs(raw, entities, self_yaw=self_yaw, obs_v2=True, ego_centric=ego_centric)


def test_rotate_to_ego_matches_mineflayer_heading():
    # yaw=0 faces North (0, -1); target straight ahead at (0, -5) -> fwd=+5, right=0
    fwd, right = rotate_to_ego(0.0, -5.0, 0.0)
    assert fwd == pytest.approx(5.0)
    assert right == pytest.approx(0.0)
    # Target to the East (+3, 0) while facing North -> fwd=0, right=+3
    fwd, right = rotate_to_ego(3.0, 0.0, 0.0)
    assert fwd == pytest.approx(0.0)
    assert right == pytest.approx(3.0)


def test_ego_centric_obs_is_strictly_invariant_under_side_swap_and_90deg_rotation():
    obs_minus_x = _scene_obs(side_sign=-1.0, ego_centric=True)
    obs_plus_x = _scene_obs(side_sign=+1.0, ego_centric=True)
    obs_rot90 = _scene_obs(side_sign=-1.0, angle_offset=math.pi / 2, ego_centric=True)

    assert obs_minus_x.shape == (V2_OBS_SIZE,)
    np.testing.assert_allclose(obs_minus_x, obs_plus_x, atol=1e-5)
    np.testing.assert_allclose(obs_minus_x, obs_rot90, atol=1e-5)

    # By contrast, legacy world-frame obs differs strongly across a side swap.
    world_minus = _scene_obs(side_sign=-1.0, ego_centric=False)
    world_plus = _scene_obs(side_sign=+1.0, ego_centric=False)
    assert float(np.max(np.abs(world_minus - world_plus))) > 0.5


def test_sequence_chunks_respect_episode_boundaries_and_length():
    dones = [False, False, True, False, False, False, False, False, True, False]
    chunks = sequence_chunks(dones, seq_len=3)
    assert chunks == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]]
    # Every chunk is contiguous and only its last element may be terminal.
    for ch in chunks:
        assert len(ch) <= 3
        assert ch == list(range(ch[0], ch[-1] + 1))
        assert not any(dones[i] for i in ch[:-1])


def test_symmetric_agent_rewards_no_residual_leakage_and_draw_penalty():
    # Equal contribution -> identical rewards.
    r1, r2 = symmetric_agent_rewards(
        team_reward=5.0,
        dealt={"A1": 4.0, "A2": 4.0},
        taken={"A1": 2.0, "A2": 2.0},
    )
    assert r1 == pytest.approx(r2)

    # Unattributed team damage must NOT be dumped exclusively onto A2.
    r1_u, r2_u = symmetric_agent_rewards(
        team_reward=6.0,
        dealt={"A1": 0.0, "A2": 0.0},
        taken={"A1": 0.0, "A2": 0.0},
    )
    assert r1_u == pytest.approx(r2_u)
    assert r1_u == pytest.approx(3.0)

    # Timeout draw penalty applies symmetrically to both agents.
    r1_d, r2_d = symmetric_agent_rewards(
        team_reward=-0.01,
        dealt={"A1": 0.0, "A2": 0.0},
        taken={"A1": 0.0, "A2": 0.0},
        timeout=True,
        draw_penalty=2.0,
    )
    assert r1_d == pytest.approx(r2_d)
    assert r1_d < -1.0


def test_opponent_pool_preserves_anchor_and_prefers_harder_opponents():
    pool = OpponentPool(max_size=3)
    anchor = {"w": torch.tensor([0.0])}
    pool.add(anchor, label="anchor")
    for i in range(1, 5):
        pool.add({"w": torch.tensor([float(i)])}, label=f"snap-{i}")
    assert len(pool) == 3
    # Anchor at index 0 is never evicted.
    assert pool._entries[0]["label"] == "anchor"

    # Record easy wins against index 0 and losses against index 2 -> PFSP prioritizes index 2.
    for _ in range(10):
        pool.record_result(0, won=True)
        pool.record_result(2, won=False)
    weights = pool.pfsp_weights()
    assert weights[2] > weights[0] * 5.0
    rng = np.random.default_rng(7)
    idx, s1, s2 = pool.sample(rng)
    assert 0 <= idx < len(pool)
    assert "w" in s1 and "w" in s2


def test_unroll_chunk_bptt_flows_gradients_and_zero_kl_on_identical_ref():
    torch.manual_seed(0)
    actor = RecurrentEntityPointerPolicy(hidden=32, heads=4, obs_v2=True, identity_size=2, a2_adapter=True)
    ref = RecurrentEntityPointerPolicy(hidden=32, heads=4, obs_v2=True, identity_size=2, a2_adapter=True)
    ref.load_state_dict(actor.state_dict())

    obs_np = np.stack([_scene_obs(-1.0, ego_centric=True) for _ in range(4)])
    obs_seq = torch.as_tensor(obs_np, dtype=torch.float32)
    act_seq = torch.tensor([[1, 1, 0, 1, 0, 0, 0, 0]] * 4, dtype=torch.long)
    init_h = (torch.zeros(32), torch.zeros(32))

    logp, ent, kl, bc = unroll_chunk(
        actor, obs_seq, act_seq, init_h, ID1, ref=ref, kl_coef=0.1, bc_coef=0.0,
    )
    assert logp.shape == (4,)
    assert ent.shape == (4,)
    assert float(kl.detach()) == pytest.approx(0.0, abs=1e-6)
    assert float(bc.detach()) == 0.0
    assert torch.isfinite(logp).all() and (ent > 0).all()

    loss = -logp.mean() - 0.01 * ent.mean() + 0.1 * kl
    loss.backward()
    # Verify RNN weights received real BPTT gradients.
    assert actor.rnn.weight_hh.grad is not None
    assert float(actor.rnn.weight_hh.grad.abs().sum()) > 0.0


def test_build_multi_env_chunks_never_crosses_env_or_episode_boundaries():
    dones_per_env = [
        [False, True, False, False],   # env 0 -> indices 0..3 -> [0,1], [2,3]
        [False, False, False, True],   # env 1 -> indices 4..7 -> [4,5,6], [7]
        [True, False, False, False],   # env 2 -> indices 8..11 -> [8], [9,10,11]
    ]
    chunks = build_multi_env_chunks(dones_per_env, seq_len=3)
    assert chunks == [[0, 1], [2, 3], [4, 5, 6], [7], [8], [9, 10, 11]]
    assert parse_ports(8930, "") == [8930]
    assert parse_ports(8930, "8930, 8931,8932,8933") == [8930, 8931, 8932, 8933]


def test_unified_pfsp_pool_adapts_scripted_weight_and_protects_pinned():
    pool = OpponentPool(max_size=4, ema_alpha=0.25)
    pool.add({"w": torch.tensor([0.0])}, label="anchor", pinned=True, min_prob=0.10)
    scripted_idx = pool.add_scripted("standard", label="scripted:standard", pinned=True, min_prob=0.20)
    for i in range(1, 5):
        pool.add({"w": torch.tensor([float(i)])}, label=f"snap-{i}", pinned=False)
    assert len(pool) == 4
    labels = [e["label"] for e in pool._entries]
    assert "anchor" in labels and "scripted:standard" in labels

    # When winning consistently vs scripted:standard, its sampling prob respects min_prob >= 0.20.
    for _ in range(15):
        pool.record_result(scripted_idx, won=True)
    prob_when_easy = float(pool.pfsp_weights()[scripted_idx])
    assert prob_when_easy >= 0.20

    # When performance vs scripted:standard suddenly drops, EMA-PFSP rapidly boosts its weight.
    for _ in range(10):
        pool.record_result(scripted_idx, won=False)
    prob_when_hard = float(pool.pfsp_weights()[scripted_idx])
    assert prob_when_hard > prob_when_easy + 0.15

    # Dual gate check enforces both standard and anchor minimums.
    assert dual_gate_passes(0.80, 0.55, std_min=0.70, anchor_min=0.50) is True
    assert dual_gate_passes(0.55, 0.65, std_min=0.70, anchor_min=0.50) is False
    assert dual_gate_passes(0.85, 0.40, std_min=0.70, anchor_min=0.50) is False


def test_reset_tactical_heads_and_selective_kl_unlock_pvp_exploration():
    torch.manual_seed(42)
    ref = RecurrentEntityPointerPolicy(hidden=32, heads=4, obs_v2=True, identity_size=2, a2_adapter=False)
    # Simulate collapsed BC tactical heads: p(off) ~ 0.9999
    with torch.no_grad():
        for h in TACTICAL_HEAD_INDICES:
            ref.action_heads[h].weight.zero_()
            ref.action_heads[h].bias.zero_()
            ref.action_heads[h].bias[0] = 10.0

    actor = RecurrentEntityPointerPolicy(hidden=32, heads=4, obs_v2=True, identity_size=2, a2_adapter=False)
    actor.load_state_dict(ref.state_dict())
    reset_tactical_heads(actor, bias_off=1.0)

    obs_seq = torch.as_tensor(np.stack([_scene_obs(-1.0, ego_centric=True) for _ in range(3)]), dtype=torch.float32)
    act_seq = torch.tensor([[1, 1, 0, 1, 1, 0, 1, 0]] * 3, dtype=torch.long)
    init_h = (torch.zeros(32), torch.zeros(32))

    # Anchored heads (target/forward/attack/use) still match ref identically -> selective KL is ~0!
    _, _, kl_selective, _ = unroll_chunk(
        actor, obs_seq, act_seq, init_h, ID1,
        ref=ref, kl_coef=0.1, kl_head_indices=ANCHORED_HEAD_INDICES,
    )
    assert float(kl_selective.detach()) == pytest.approx(0.0, abs=1e-5)

    # Full-head KL would explode because tactical heads moved away from collapsed BC logits.
    _, _, kl_full, _ = unroll_chunk(
        actor, obs_seq, act_seq, init_h, ID1,
        ref=ref, kl_coef=0.1, kl_head_indices=None,
    )
    assert float(kl_full.detach()) > 1.0

    # Tactical heads (e.g. shield head 3) now probe 'on' at ~27% instead of 0.004%.
    with torch.no_grad():
        out = actor.forward_obs(obs_seq[0], max_entities=7, identity=ID1)
        p_shield_on = float(torch.softmax(out.action_logits[3], dim=-1)[0, 1])
        assert 0.15 < p_shield_on < 0.40


def test_mixed_player_and_mob_ego_obs_encoding_and_side_invariance():
    from mc_rl.entity_archetypes import CLASS_INDEX, CLASS_SIZE
    from mc_rl.entity_pointer import obs_to_tokens_v2

    def make_mixed(side_sign: float) -> np.ndarray:
        # Mirror across 180 deg: side_sign=-1 -> facing +x (yaw=-pi/2), +1 -> facing -x (yaw=+pi/2)
        s = -1.0 if side_sign < 0 else 1.0
        yaw = -math.pi / 2 if s < 0 else math.pi / 2
        raw = [0.0] * 40
        raw[0] = 1.0; raw[5] = s * 3.5 / 12.0; raw[6] = 0.0; raw[7] = 8.5 / 12.0; raw[8] = 1.0; raw[12] = 1.0; raw[23] = 0.9
        ents = [
            {
                "present": True, "id": 10, "kind": "player", "name": "NvnB14",
                "isPlayer": True, "isAlly": False, "isTarget": True,
                "dx": -s * 7.0, "dy": 0.0, "dz": -s * 1.5, "distance": math.hypot(7.0, 1.5),
                "vx": 0.0, "vy": 0.0, "vz": 0.0, "height": 1.8, "health": 20.0, "visible": 1, "threat": 0,
                "weaponTier": 3, "armorTier": 0, "shield": 1, "bow": 0, "potion": 0,
            },
            {
                "present": True, "id": 11, "kind": "skeleton", "name": "skeleton_B2",
                "isPlayer": False, "isAlly": False, "isTarget": True,
                "dx": -s * 7.0, "dy": 0.0, "dz": 0.0, "distance": 7.0,
                "vx": 0.0, "vy": 0.0, "vz": 0.0, "height": 1.99, "health": 20.0, "visible": 1, "threat": 0,
                "weaponTier": 0, "armorTier": 0, "shield": 0, "bow": 1, "potion": 0,
                "bowDrawn": 1, "projectileNearby": 1, "aggroOnLearner": 1,
            },
            {
                "present": True, "id": 12, "kind": "creeper", "name": "creeper_B3",
                "isPlayer": False, "isAlly": False, "isTarget": True,
                "dx": -s * 2.5, "dy": 0.0, "dz": s * 1.0, "distance": math.hypot(2.5, 1.0),
                "vx": 0.0, "vy": 0.0, "vz": 0.0, "height": 1.7, "health": 20.0, "visible": 1, "threat": 1,
                "creeperFuse": 1, "aggroOnLearner": 1,
            },
        ]
        return build_nvn_obs(raw, ents, self_yaw=yaw, obs_v2=True, ego_centric=True)

    obs_a = make_mixed(-1.0)
    obs_b = make_mixed(+1.0)
    np.testing.assert_allclose(obs_a, obs_b, atol=1e-5)

    _, slot, _, types, equip, special = obs_to_tokens_v2(obs_a, max_entities=7)
    # Slot 0=player, Slot 1=skeleton (ranged_bow + bow + bowDrawn + projectileNearby), Slot 2=creeper (explosive + fuse)
    assert int(types[0, :CLASS_SIZE].argmax()) == CLASS_INDEX["player"]
    assert int(types[1, :CLASS_SIZE].argmax()) == CLASS_INDEX["ranged_bow"]
    assert int(types[2, :CLASS_SIZE].argmax()) == CLASS_INDEX["explosive"]
    assert float(slot[1, 5]) == 1.0 and float(slot[2, 6]) == 1.0  # typeSkeleton / typeCreeper flags
    assert float(slot[0, 1]) == 1.0 and float(slot[1, 1]) == 0.0  # isPlayer
    assert float(equip[1, 10]) == 1.0                             # skeleton bow flag
    assert float(special[1, 1]) == 1.0 and float(special[1, 2]) == 1.0  # bowDrawn & projectileNearby
    assert float(special[2, 0]) == 1.0                            # creeperFuse


def test_latent_role_shared_policy_and_entity_value_net():
    from mc_rl.train_shared_nvn import EntityValueNet, parse_size_list

    torch.manual_seed(11)
    model = RecurrentEntityPointerPolicy(hidden=32, heads=4, obs_v2=True, identity_size=0, a2_adapter=False, num_roles=3)
    critic = EntityValueNet(hidden=32, heads=4)
    obs = torch.as_tensor(_scene_obs(-1.0, ego_centric=True), dtype=torch.float32)
    out = model.forward_obs(obs, max_entities=7)
    assert model.last_role_probs is not None
    assert model.last_role_probs.shape == (1, 3)
    assert float(model.last_role_probs.sum().detach()) == pytest.approx(1.0, abs=1e-5)

    # Verify gradients flow through both role_selector and role_embeddings.
    loss = out.target_logits.pow(2).mean()
    loss.backward()
    assert model.role_selector.weight.grad is not None
    assert model.role_embeddings.grad is not None

    # Variable-N critic works on batch of any size with 5-d team stats.
    v = critic(obs.unsqueeze(0).repeat(4, 1), torch.zeros(4, 5))
    assert v.shape == (4, 1)
    assert parse_size_list("2v2,3v3,4v4") == [(2, 2), (3, 3), (4, 4)]


def test_self_equip_awareness_shield_masking_and_kite_shaping():
    from mc_rl.entity_pointer import SELF_EQUIP_SIZE, SELF_SIZE, V2_OBS_SIZE, V3_OBS_SIZE
    from mc_rl.train_mappo_independent import unroll_chunk
    from mc_rl.train_shared_nvn import EntityValueNet, no_shield_kite_shaping, parse_scenario_list

    torch.manual_seed(23)
    base_v2 = RecurrentEntityPointerPolicy(hidden=32, heads=4, obs_v2=True, num_roles=2, self_equip_size=0)
    actor = RecurrentEntityPointerPolicy(hidden=32, heads=4, obs_v2=True, num_roles=2, self_equip_size=SELF_EQUIP_SIZE)
    actor.load_state_dict(base_v2.state_dict(), strict=False)
    ref = RecurrentEntityPointerPolicy(hidden=32, heads=4, obs_v2=True, num_roles=2, self_equip_size=SELF_EQUIP_SIZE)
    ref.load_state_dict(actor.state_dict())

    obs_v2 = _scene_obs(-1.0, ego_centric=True)
    assert obs_v2.shape == (V2_OBS_SIZE,)
    obs_shield = np.concatenate([obs_v2, np.array([1.0, 0.6, 0.0, 1.0], dtype=np.float32)])
    obs_noshield = np.concatenate([obs_v2, np.array([0.0, 0.6, 0.0, 0.2], dtype=np.float32)])
    assert obs_shield.shape == (V3_OBS_SIZE,)

    # Zero-init warm start: shielded logits match v2 exactly!
    with torch.no_grad():
        o2 = base_v2.forward_obs(obs_v2, max_entities=7)
        o3 = actor.forward_obs(obs_shield, max_entities=7)
        torch.testing.assert_close(o2.target_logits, o3.target_logits, atol=1e-5, rtol=0)
        for l2, l3 in zip(o2.action_logits, o3.action_logits):
            torch.testing.assert_close(l2, l3, atol=1e-5, rtol=0)

    # Unshielded: shield=1 is hard-masked out so act() never raises a nonexistent shield.
    with torch.no_grad():
        actor.action_heads[3].bias.copy_(torch.tensor([-5.0, 5.0]))  # strongly prefer shield=1 if unmasked
        a_sh, _, _, _ = actor.act(obs_shield, max_entities=7, deterministic=True)
        a_no, _, _, _ = actor.act(obs_noshield, max_entities=7, deterministic=True)
        assert int(a_sh[4]) == 1
        assert int(a_no[4]) == 0

    # BPTT + KL on unshielded chunks must be finite and flow gradients into self_equip_proj.
    obs_seq = torch.as_tensor(np.stack([obs_noshield] * 4), dtype=torch.float32)
    act_seq = torch.tensor([[1, 2, 1, 0, 0, 0, 1, 0]] * 4, dtype=torch.long)
    lp, ent, kl, _ = unroll_chunk(actor, obs_seq, act_seq, (torch.zeros(32), torch.zeros(32)), None, ref=ref, kl_coef=0.05)
    loss = -lp.mean() - 0.01 * ent.mean() + 0.05 * kl
    assert torch.isfinite(loss)
    loss.backward()
    assert actor.encoder.self_equip_proj.weight.grad is not None

    # Critic handles v3 obs cleanly.
    critic = EntityValueNet(hidden=32, heads=4, self_equip_size=SELF_EQUIP_SIZE)
    assert critic(obs_seq, torch.zeros(4, 5)).shape == (4, 1)

    # Kite shaping: zero when shielded; positive on cooldown retreat & ready approach when unshielded.
    def mk_v3(dist: float, has_shield: float, cd: float) -> np.ndarray:
        o = np.zeros(V3_OBS_SIZE, dtype=np.float32)
        o[SELF_SIZE + 0] = 1.0
        o[SELF_SIZE + 2] = 0.0
        o[SELF_SIZE + 8] = dist / 16.0
        o[V2_OBS_SIZE + 0] = has_shield
        o[V2_OBS_SIZE + 3] = cd
        return o

    assert no_shield_kite_shaping(mk_v3(2.5, 1.0, 0.2), mk_v3(3.2, 1.0, 0.4), kite_coef=0.1) == 0.0
    assert no_shield_kite_shaping(mk_v3(2.5, 0.0, 0.2), mk_v3(3.2, 0.0, 0.4), kite_coef=0.1) == pytest.approx(0.07, abs=1e-5)
    assert no_shield_kite_shaping(mk_v3(4.0, 0.0, 0.95), mk_v3(3.2, 0.0, 1.0), kite_coef=0.1) == pytest.approx(0.08, abs=1e-5)

    parsed = parse_scenario_list("2v2@default,2v2@sword,1v1@bare,2v2@sword/default,1v2@sword:zombie+skeleton")
    assert parsed == [
        (2, 2, [], "default", "default"),
        (2, 2, [], "sword", "sword"),
        (1, 1, [], "bare", "bare"),
        (2, 2, [], "sword", "default"),
        (1, 0, ["zombie", "skeleton"], "sword", "default"),
    ]


def test_role_film_and_unsupervised_mi_repulsion_specialize_without_labels():
    from mc_rl.entity_pointer import SELF_EQUIP_SIZE, V2_OBS_SIZE
    from mc_rl.train_shared_nvn import parse_scenario_list

    torch.manual_seed(31)
    model = RecurrentEntityPointerPolicy(
        hidden=32, heads=4, obs_v2=True, num_roles=2,
        self_equip_size=SELF_EQUIP_SIZE, role_film=True,
    )
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    base_v2 = _scene_obs(-1.0, ego_centric=True)
    # Two teammates with distinct selfEquip (tank vs glass_dps); NO role labels are given!
    obs_tank = torch.as_tensor(np.concatenate([base_v2, np.array([1.0, 0.0, 0.8, 1.0], dtype=np.float32)]), dtype=torch.float32).unsqueeze(0)
    obs_dps = torch.as_tensor(np.concatenate([base_v2, np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32)]), dtype=torch.float32).unsqueeze(0)

    # Pure unsupervised MI + within-team dot-product repulsion should cleanly split them.
    for _ in range(40):
        pa = model.role_probs_from_obs(obs_tank, max_entities=7)
        pb = model.role_probs_from_obs(obs_dps, max_entities=7)
        assert pa is not None and pb is not None
        dot = (pa * pb).sum(dim=-1).mean()
        both = torch.cat([pa, pb], dim=0).clamp_min(1e-6)
        mp = both.mean(dim=0).clamp_min(1e-6)
        m_ent = -(mp * mp.log()).sum()
        c_ent = -(both * both.log()).sum(dim=-1).mean()
        loss = dot + 0.5 * c_ent - 0.5 * m_ent
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        pa = model.role_probs_from_obs(obs_tank, max_entities=7)[0]
        pb = model.role_probs_from_obs(obs_dps, max_entities=7)[0]
        sep = abs(float(pa[0]) - float(pb[0]))
        c_ent_final = float(-(pa.clamp_min(1e-6) * pa.clamp_min(1e-6).log()).sum())
        assert sep > 0.85, f"expected sharp emergent role separation, got pa={pa.tolist()} pb={pb.tolist()}"
        assert c_ent_final < 0.25, f"expected sharp commitment, got cond_ent={c_ent_final}"
        # Verify forward_obs + FiLM gradients work cleanly
        out = model.forward_obs(obs_tank[0], max_entities=7)
        assert out.target_logits.shape == (1, 8)
    assert parse_scenario_list("2v1@tank+glass_dps:ravager")[0] == (2, 0, ["ravager"], "tank+glass_dps", "default")
