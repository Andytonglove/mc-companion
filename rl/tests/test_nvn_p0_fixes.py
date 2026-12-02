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


def test_self_state_12d_obs_backward_compat_and_zero_init_expansion(tmp_path):
    """12-d extended selfEquip (terrain/food/shield_up/recent_dmg) must:
    1) Slice cleanly to 721-d for legacy self_equip_size=4 checkpoints.
    2) Expand cleanly to 729-d for self_equip_size=12, with raw back-fill if 4-d given.
    3) Zero-init warm-start from 4-d -> 12-d with bit-identical step-0 logits & shield masking.
    """
    from mc_rl.entity_pointer import SELF_EQUIP_SIZE, SELF_STATE_SIZE, V3_OBS_SIZE, V4_OBS_SIZE
    from mc_rl.nvn_target_env import build_nvn_obs
    from mc_rl.train_shared_nvn import load_shared_policy, save_shared_policy

    raw = np.zeros(40, dtype=np.float32)
    raw[0] = 0.75
    raw[24] = 0.20  # recent_damage
    raw[29] = 1.0   # obs_front
    raw[30] = 0.0   # obs_left
    raw[31] = 1.0   # obs_right
    raw[32] = 1.0   # obs_back
    raw[36] = 1.0   # shield_raised
    ents = [{"present": True, "kind": "zombie", "isAlly": False, "distance": 3.0, "dx": 3.0, "dz": 0.0, "health": 20.0}]
    se12 = [0.0, 0.4, 0.0, 0.9, 1.0, 0.0, 1.0, 1.0, 1.0, 0.85, 0.0, 0.2]

    obs_v3 = build_nvn_obs(raw, ents, obs_v2=True, ego_centric=True, self_equip=se12, self_equip_size=SELF_EQUIP_SIZE)
    assert obs_v3.shape == (V3_OBS_SIZE,)
    assert np.allclose(obs_v3[-4:], se12[:4])

    obs_v4 = build_nvn_obs(raw, ents, obs_v2=True, ego_centric=True, self_equip=se12, self_equip_size=SELF_STATE_SIZE)
    assert obs_v4.shape == (V4_OBS_SIZE,)
    assert np.allclose(obs_v4[-12:], se12)

    # Legacy 4-d selfEquip requested at 12-d automatically back-fills obstacles/shield/damage from raw.
    obs_backfill = build_nvn_obs(raw, ents, obs_v2=True, ego_centric=True, self_equip=se12[:4], self_equip_size=SELF_STATE_SIZE)
    assert obs_backfill.shape == (V4_OBS_SIZE,)
    assert np.allclose(obs_backfill[-8:-4], [1.0, 0.0, 1.0, 1.0])
    assert abs(float(obs_backfill[-2]) - 1.0) < 1e-6
    assert abs(float(obs_backfill[-1]) - 0.2) < 1e-6

    # Save a 4-d checkpoint, warm-start into a 12-d model, and verify identical step-0 outputs.
    torch.manual_seed(42)
    base_model = RecurrentEntityPointerPolicy(
        hidden=32, heads=4, obs_v2=True, num_roles=2,
        self_equip_size=SELF_EQUIP_SIZE, role_film=True,
    ).eval()
    ckpt_path = tmp_path / "base_4d.pt"
    save_shared_policy(base_model, ckpt_path, ego_centric=True)

    expanded, _ = load_shared_policy(str(ckpt_path), num_roles=2, self_equip_size=SELF_STATE_SIZE, role_film=True)
    expanded.eval()
    assert expanded.self_equip_size == SELF_STATE_SIZE
    assert torch.all(expanded.encoder.self_equip_proj.weight[:, 4:] == 0.0)
    assert expanded.role_equip_skip is not None
    assert torch.all(expanded.role_equip_skip.weight[:, 4:] == 0.0)

    with torch.no_grad():
        out_base = base_model.forward_obs(obs_v3, max_entities=7)
        out_exp = expanded.forward_obs(obs_v4, max_entities=7)
        assert torch.allclose(out_base.target_logits, out_exp.target_logits, atol=1e-5)
        for lb, le in zip(out_base.action_logits, out_exp.action_logits):
            assert torch.allclose(lb, le, atol=1e-5)
        # Shield head (index 3) must remain hard-masked when se12[0] == 0.0
        assert float(out_exp.action_logits[3][0, 1]) < -1e3


def test_stage1_taken_coef_and_pack_kite_shaping():
    """Verify configurable taken_coef and all 4 components of pack_kite_shaping."""
    from mc_rl.entity_pointer import SELF_STATE_SIZE
    from mc_rl.nvn_target_env import build_nvn_obs
    from mc_rl.train_shared_nvn import pack_kite_shaping, parse_float_range

    # 1. Configurable taken_coef in symmetric_agent_rewards
    r_default = symmetric_agent_rewards(0.0, {"A1": 4.0}, {"A1": 4.0}, agents=("A1",), alpha=1.0)
    r_strict = symmetric_agent_rewards(0.0, {"A1": 4.0}, {"A1": 4.0}, agents=("A1",), alpha=1.0, taken_coef=1.25)
    assert abs(r_default[0] - (4.0 - 0.6 * 4.0)) < 1e-6
    assert abs(r_strict[0] - (4.0 - 1.25 * 4.0)) < 1e-6
    assert r_strict[0] < 0.0 < r_default[0]

    raw = np.zeros(40, dtype=np.float32)

    def mk_obs(ents, *, has_shield=0.0, cd=0.3):
        se = [has_shield, 0.4, 0.0, cd, 0, 0, 0, 0, 0, 1.0, 0, 0]
        return build_nvn_obs(raw, ents, obs_v2=True, ego_centric=True, self_equip=se, self_equip_size=SELF_STATE_SIZE)

    # 2. Anti-surround penalty: two enemies on opposite sides (180 deg) vs same side (0 deg)
    pincer_prev = mk_obs([
        {"present": True, "kind": "zombie", "isAlly": False, "distance": 3.0, "dx": 3.0, "dz": 0.0, "health": 20.0},
        {"present": True, "kind": "zombie", "isAlly": False, "distance": 3.0, "dx": -3.0, "dz": 0.0, "health": 20.0},
    ], cd=0.82)
    same_side = mk_obs([
        {"present": True, "kind": "zombie", "isAlly": False, "distance": 3.0, "dx": 3.0, "dz": 0.2, "health": 20.0},
        {"present": True, "kind": "zombie", "isAlly": False, "distance": 3.0, "dx": 3.0, "dz": -0.2, "health": 20.0},
    ], cd=0.82)
    r_pincer = pack_kite_shaping(pincer_prev, pincer_prev, pack_kite_coef=0.12, anti_surround_penalty=0.05)
    r_herded = pack_kite_shaping(same_side, same_side, pack_kite_coef=0.12, anti_surround_penalty=0.05)
    assert abs(r_pincer - (-0.05)) < 1e-6
    assert abs(r_herded) < 1e-6

    # 3. Melee centroid retreat on cooldown (< 0.80) inside 3.5 blocks
    melee_close = mk_obs([
        {"present": True, "kind": "zombie", "isAlly": False, "distance": 2.4, "dx": 2.4, "dz": 0.0, "health": 20.0},
        {"present": True, "kind": "zombie", "isAlly": False, "distance": 2.8, "dx": 2.8, "dz": 0.3, "health": 20.0},
    ], cd=0.35)
    melee_backed = mk_obs([
        {"present": True, "kind": "zombie", "isAlly": False, "distance": 3.2, "dx": 3.2, "dz": 0.0, "health": 20.0},
        {"present": True, "kind": "zombie", "isAlly": False, "distance": 3.6, "dx": 3.6, "dz": 0.3, "health": 20.0},
    ], cd=0.50)
    r_retreat = pack_kite_shaping(melee_close, melee_backed, pack_kite_coef=0.15, anti_surround_penalty=0.0)
    r_rush_cd = pack_kite_shaping(melee_backed, melee_close, pack_kite_coef=0.15, anti_surround_penalty=0.0)
    assert r_retreat > 0.08
    assert r_rush_cd < -0.05

    # 4. Creeper fuse emergency retreat overrides approach
    creeper_near = mk_obs([
        {"present": True, "kind": "creeper", "isAlly": False, "distance": 2.5, "dx": 2.5, "dz": 0.0, "health": 20.0, "creeperFuse": 1},
    ], cd=1.0)
    creeper_far = mk_obs([
        {"present": True, "kind": "creeper", "isAlly": False, "distance": 3.5, "dx": 3.5, "dz": 0.0, "health": 20.0, "creeperFuse": 1},
    ], cd=1.0)
    r_creeper_escape = pack_kite_shaping(creeper_near, creeper_far, pack_kite_coef=0.12, creeper_coef=0.30, anti_surround_penalty=0.0)
    assert r_creeper_escape > 0.25

    # 5. Ranged / bow enemy close-in pressure rewards closing on skeleton (never running away)
    sk_far = mk_obs([
        {"present": True, "kind": "skeleton", "isAlly": False, "distance": 6.0, "dx": 6.0, "dz": 0.0, "health": 20.0, "bow": 1},
    ], cd=0.3)
    sk_closer = mk_obs([
        {"present": True, "kind": "skeleton", "isAlly": False, "distance": 5.0, "dx": 5.0, "dz": 0.0, "health": 20.0, "bow": 1},
    ], cd=0.5)
    r_sk_rush = pack_kite_shaping(sk_far, sk_closer, pack_kite_coef=0.12, ranged_rush_coef=0.20, anti_surround_penalty=0.0)
    r_sk_flee = pack_kite_shaping(sk_closer, sk_far, pack_kite_coef=0.12, ranged_rush_coef=0.20, anti_surround_penalty=0.0)
    assert r_sk_rush > 0.15
    assert r_sk_flee < -0.05

    assert parse_float_range("2.8,6.0") == (2.8, 6.0)
    assert parse_float_range("") is None


def test_stage2_spatial_grid_zero_init_warmstart_and_food_shaping(tmp_path):
    """Verify 2.5D 9x11x11 Voxel-as-Channels + entity overlay, zero-init warm-start, and food shaping."""
    from mc_rl.entity_pointer import SELF_STATE_SIZE, SPATIAL_GRID_SIZE, V4_OBS_SIZE, V5_OBS_SIZE
    from mc_rl.nvn_target_env import build_nvn_obs, build_spatial_grid
    from mc_rl.train_shared_nvn import (
        EntityValueNet,
        food_sustain_shaping,
        load_shared_policy,
        parse_terrain_mix,
        save_shared_policy,
    )

    raw = np.zeros(40, dtype=np.float32)
    raw[0] = 0.5  # 10 HP
    # yaw=0 -> forward=(0, -1), right=(1, 0)
    ents = [
        {"present": True, "kind": "zombie", "isAlly": False, "distance": 3.0, "dx": 0.0, "dz": -3.0, "health": 20.0},
        {"present": True, "kind": "skeleton", "isAlly": False, "distance": 12.0, "dx": 0.0, "dz": -12.0, "bow": 1, "health": 20.0},
        {"present": True, "kind": "creeper", "isAlly": False, "distance": 2.0, "dx": 2.0, "dz": 0.0, "creeperFuse": 1, "health": 20.0},
        {"present": True, "kind": "player", "isAlly": True, "distance": 2.0, "dx": -2.0, "dz": 0.0, "health": 20.0},
    ]
    tgrid = np.zeros((5, 11, 11), dtype=np.float32)
    tgrid[0] = 1.0  # floor
    tgrid[2, 3, 5] = 1.0  # cover pillar 2 blocks ahead
    tgrid[3, 5, 5] = 1.0  # cave low ceiling overhead
    tgrid[4, 8, 5] = 1.0  # hazard behind

    grid = build_spatial_grid(tgrid.reshape(-1), ents, self_yaw=0.0, grid_size=11)
    assert grid.shape == (9, 11, 11)
    assert grid[2, 3, 5] == 1.0  # cover preserved
    assert grid[3, 5, 5] == 1.0  # cave ceiling preserved
    assert grid[4, 8, 5] == 1.0  # hazard preserved
    assert grid[5, 2, 5] == 1.0  # melee zombie 3 blocks ahead -> row 5-3=2, col 5
    assert grid[6, 0, 5] == 1.0  # distant skeleton 12 blocks ahead clamped to perimeter row 0, col 5
    assert grid[7, 5, 7] == 1.0  # fusing creeper 2 blocks right -> row 5, col 5+2=7
    assert grid[8, 5, 3] == 1.0  # ally 2 blocks left -> row 5, col 5-2=3

    se12 = [0.0, 0.4, 0.0, 1.0, 0, 0, 0, 0, 1.0, 0.7, 0.0, 0.0]
    obs_v4 = build_nvn_obs(raw, ents, obs_v2=True, ego_centric=True, self_equip=se12, self_equip_size=SELF_STATE_SIZE)
    obs_v5 = build_nvn_obs(
        raw, ents, obs_v2=True, ego_centric=True, self_equip=se12, self_equip_size=SELF_STATE_SIZE,
        terrain_grid=tgrid.reshape(-1), spatial_grid=SPATIAL_GRID_SIZE,
    )
    assert obs_v4.shape == (V4_OBS_SIZE,)
    assert obs_v5.shape == (V5_OBS_SIZE,)

    # Zero-init warm-start from non-spatial v4 checkpoint into spatial_grid=11 v5 model
    torch.manual_seed(7)
    base_v4 = RecurrentEntityPointerPolicy(
        hidden=32, heads=4, obs_v2=True, num_roles=2,
        self_equip_size=SELF_STATE_SIZE, role_film=True, spatial_grid=0,
    ).eval()
    ckpt = tmp_path / "v4_flat.pt"
    save_shared_policy(base_v4, ckpt, ego_centric=True)

    spatial_v5, _ = load_shared_policy(
        str(ckpt), num_roles=2, self_equip_size=SELF_STATE_SIZE, role_film=True, spatial_grid=11,
    )
    spatial_v5.eval()
    assert spatial_v5.spatial_grid == 11
    with torch.no_grad():
        o4 = base_v4.forward_obs(obs_v4, max_entities=7)
        o5 = spatial_v5.forward_obs(obs_v5, max_entities=7)
        assert torch.allclose(o4.target_logits, o5.target_logits, atol=1e-5)
        for la, lb in zip(o4.action_logits, o5.action_logits):
            assert torch.allclose(la, lb, atol=1e-5)

    # Critic and actor gradient flow on v5 spatial obs
    critic = EntityValueNet(hidden=32, heads=4, self_equip_size=SELF_STATE_SIZE, spatial_grid=11)
    v_out = critic(torch.as_tensor(obs_v5).unsqueeze(0), torch.zeros(1, 5))
    v_out.sum().backward()
    assert critic.encoder.spatial_encoder is not None
    assert critic.encoder.spatial_encoder.out_proj.weight.grad is not None

    # Food sustain shaping: safe eating behind cover / > 3.5 blocks vs unsafe close-range eating
    safe_ents = [{"present": True, "kind": "zombie", "isAlly": False, "distance": 4.2, "dx": 4.2, "dz": 0.0, "health": 20.0, "visible": 1}]
    close_ents = [{"present": True, "kind": "zombie", "isAlly": False, "distance": 1.8, "dx": 1.8, "dz": 0.0, "health": 20.0, "visible": 1}]
    cover_ents = [{"present": True, "kind": "skeleton", "isAlly": False, "distance": 2.2, "dx": 2.2, "dz": 0.0, "health": 20.0, "visible": 0}]
    o_safe = build_nvn_obs(raw, safe_ents, obs_v2=True, ego_centric=True, self_equip=se12, self_equip_size=SELF_STATE_SIZE)
    raw_healed = raw.copy(); raw_healed[0] = 0.65
    o_healed = build_nvn_obs(raw_healed, safe_ents, obs_v2=True, ego_centric=True, self_equip=se12, self_equip_size=SELF_STATE_SIZE)
    o_close = build_nvn_obs(raw, close_ents, obs_v2=True, ego_centric=True, self_equip=se12, self_equip_size=SELF_STATE_SIZE)
    o_cover = build_nvn_obs(raw, cover_ents, obs_v2=True, ego_centric=True, self_equip=se12, self_equip_size=SELF_STATE_SIZE)
    assert food_sustain_shaping(o_safe, o_safe, 1, food_coef=0.5) > 0.1
    assert food_sustain_shaping(o_cover, o_cover, 1, food_coef=0.5) > 0.1
    assert food_sustain_shaping(o_safe, o_healed, 1, food_coef=0.5) > 1.5
    assert food_sustain_shaping(o_close, o_close, 1, food_coef=0.5) < -0.1

    mix = parse_terrain_mix("flat:0.3,micro:0.5,cave:0.2")
    assert len(mix) == 3 and abs(sum(p for _, p in mix) - 1.0) < 1e-6


def test_use_head_physical_masking_and_zero_grad():
    from mc_rl.entity_pointer import SELF_STATE_SIZE, SPATIAL_GRID_SIZE

    torch.manual_seed(31)
    model = RecurrentEntityPointerPolicy(
        hidden=32, heads=4, obs_v2=True, num_roles=2,
        self_equip_size=SELF_STATE_SIZE, role_film=True, spatial_grid=SPATIAL_GRID_SIZE,
    )
    with torch.no_grad():
        # Strongly prefer use=1 if unmasked
        model.action_heads[6].bias.copy_(torch.tensor([-5.0, 5.0, 4.0]))

    raw = np.zeros(40, dtype=np.float32); raw[0] = 0.55
    ents = [{"present": True, "kind": "zombie", "isAlly": False, "distance": 4.0, "dx": 4.0, "dz": 0.0, "health": 20.0, "visible": 1}]
    tgrid = np.zeros(5 * 11 * 11, dtype=np.float32)

    obs_nofood = build_nvn_obs(
        raw, ents, obs_v2=True, ego_centric=True,
        self_equip=[0.0, 0.4, 0.0, 1.0, 0, 0, 0, 0, 0.0, 0.6, 0.0, 0.0],
        self_equip_size=SELF_STATE_SIZE, terrain_grid=tgrid, spatial_grid=SPATIAL_GRID_SIZE,
    )
    obs_full = build_nvn_obs(
        raw, ents, obs_v2=True, ego_centric=True,
        self_equip=[0.0, 0.4, 0.0, 1.0, 0, 0, 0, 0, 1.0, 1.0, 0.0, 0.0],
        self_equip_size=SELF_STATE_SIZE, terrain_grid=tgrid, spatial_grid=SPATIAL_GRID_SIZE,
    )
    obs_hungry = build_nvn_obs(
        raw, ents, obs_v2=True, ego_centric=True,
        self_equip=[0.0, 0.4, 0.0, 1.0, 0, 0, 0, 0, 1.0, 0.8, 0.0, 0.0],
        self_equip_size=SELF_STATE_SIZE, terrain_grid=tgrid, spatial_grid=SPATIAL_GRID_SIZE,
    )

    with torch.no_grad():
        a_nf, _, _, _ = model.act(obs_nofood, max_entities=7, deterministic=True)
        a_fl, _, _, _ = model.act(obs_full, max_entities=7, deterministic=True)
        a_hg, _, _, _ = model.act(obs_hungry, max_entities=7, deterministic=True)
        assert int(a_nf[7]) == 0
        assert int(a_fl[7]) == 0
        assert int(a_hg[7]) == 1

    # Masked steps must produce zero gradient on action_heads[6] so non-food steps never suppress use=1.
    model.zero_grad()
    lp_m, ent_m, _, _ = model.evaluate_obs_actions(
        torch.as_tensor(np.stack([obs_nofood, obs_full]), dtype=torch.float32),
        torch.tensor([[1, 1, 0, 0, 0, 0, 1, 0], [1, 1, 0, 0, 0, 0, 1, 0]], dtype=torch.long),
        max_entities=7,
    )
    (-lp_m.mean() - 0.01 * ent_m.mean()).backward()
    assert model.action_heads[6].bias.grad is not None
    assert float(model.action_heads[6].bias.grad.abs().max()) < 1e-6

    # Unmasked hungry-with-food step must backpropagate non-zero gradient into action_heads[6].
    model.zero_grad()
    lp_h, ent_h, _, _ = model.evaluate_obs_actions(
        torch.as_tensor(obs_hungry, dtype=torch.float32).unsqueeze(0),
        torch.tensor([[1, 1, 0, 0, 0, 0, 1, 1]], dtype=torch.long),
        max_entities=7,
    )
    (-lp_h.mean() - 0.01 * ent_h.mean()).backward()
    assert float(model.action_heads[6].bias.grad.abs().max()) > 1e-3
