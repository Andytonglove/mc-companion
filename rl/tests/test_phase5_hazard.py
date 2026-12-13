"""Unit tests for Phase 5 hazard-terrain shaping, pillager mapping, and terrain-mix parsing."""
from __future__ import annotations

import math

import pytest

from mc_rl.nvn_target_env import build_spatial_grid
from mc_rl.train_shared_nvn import (
    HAZARD_TERRAIN_MODES,
    hazard_terrain_shaping,
    parse_scenario_list,
    parse_terrain_mix,
)


@pytest.mark.parametrize("mode", ["flat", "micro", "cave"])
def test_hazard_shaping_zero_on_non_hazard_terrains(mode: str):
    bonus, dropped, cd = hazard_terrain_shaping(
        terrain_mode=mode,
        in_water_prev=True,
        in_water_now=True,
        fall_damage=7.0,
        self_y=70.0,
        shield_blocked=True,
        shield_mode="live",
        cliff_dropped_already=False,
        water_exit_cooldown=0,
    )
    assert bonus == 0.0
    assert dropped is False
    assert cd == 0


def test_hazard_shaping_fall_damage_and_oneshot_cliff_drop():
    b1, dropped1, _ = hazard_terrain_shaping(
        terrain_mode="cliff",
        in_water_prev=False,
        in_water_now=False,
        fall_damage=7.0,
        self_y=70.0,
        shield_blocked=False,
        shield_mode="off",
        cliff_dropped_already=False,
        water_exit_cooldown=0,
    )
    assert math.isclose(b1, -(0.35 * 7.0) - 1.50, rel_tol=1e-6)
    assert dropped1 is True

    # Subsequent step still at cliff bottom: no second cliff_drop_penalty
    b2, dropped2, _ = hazard_terrain_shaping(
        terrain_mode="cliff",
        in_water_prev=False,
        in_water_now=False,
        fall_damage=0.0,
        self_y=70.0,
        shield_blocked=False,
        shield_mode="off",
        cliff_dropped_already=dropped1,
        water_exit_cooldown=0,
    )
    assert b2 == 0.0
    assert dropped2 is True


def test_hazard_shaping_water_step_and_exit_cooldown():
    # Staying in water incurs -0.04 per step
    b_in, _, cd0 = hazard_terrain_shaping(
        terrain_mode="riverbank",
        in_water_prev=False,
        in_water_now=True,
        fall_damage=0.0,
        self_y=78.5,
        shield_blocked=False,
        shield_mode="off",
        water_exit_cooldown=0,
    )
    assert math.isclose(b_in, -0.04, rel_tol=1e-6)
    assert cd0 == 0

    # Climbing out of water earns +0.25 and starts 30-step cooldown
    b_exit, _, cd1 = hazard_terrain_shaping(
        terrain_mode="riverbank",
        in_water_prev=True,
        in_water_now=False,
        fall_damage=0.0,
        self_y=80.0,
        shield_blocked=False,
        shield_mode="off",
        water_exit_cooldown=0,
    )
    assert math.isclose(b_exit, 0.25, rel_tol=1e-6)
    assert cd1 == 30

    # Re-exiting immediately while on cooldown earns 0.0 (no shoreline farming)
    b_farm, _, cd2 = hazard_terrain_shaping(
        terrain_mode="riverbank",
        in_water_prev=True,
        in_water_now=False,
        fall_damage=0.0,
        self_y=80.0,
        shield_blocked=False,
        shield_mode="off",
        water_exit_cooldown=cd1,
    )
    assert b_farm == 0.0
    assert cd2 == 29


def test_hazard_shaping_shield_block_penalty_only_in_live_mode():
    b_off, _, _ = hazard_terrain_shaping(
        terrain_mode="outpost_slope",
        in_water_prev=False,
        in_water_now=False,
        fall_damage=0.0,
        self_y=80.0,
        shield_blocked=True,
        shield_mode="off",
    )
    assert b_off == 0.0

    b_live, _, _ = hazard_terrain_shaping(
        terrain_mode="outpost_slope",
        in_water_prev=False,
        in_water_now=False,
        fall_damage=0.0,
        self_y=80.0,
        shield_blocked=True,
        shield_mode="live",
    )
    assert math.isclose(b_live, -0.03, rel_tol=1e-6)


def test_phase5_terrain_mix_and_pillager_scenarios():
    mix = parse_terrain_mix("flat:0.25,micro:0.10,cave:0.10,cliff:0.20,riverbank:0.20,outpost_slope:0.15")
    assert set(m for m, _ in mix) == {"flat", "micro", "cave", "cliff", "riverbank", "outpost_slope"}
    assert math.isclose(sum(p for _, p in mix), 1.0, rel_tol=1e-6)
    assert {"cliff", "riverbank", "outpost_slope"} == set(HAZARD_TERRAIN_MODES)

    parsed = parse_scenario_list("1v2@stone_noshield:pillager+zombie,1v3@sword_food:pillager+zombie+creeper")
    assert parsed[0] == (1, 0, ["pillager", "zombie"], "stone_noshield", "default")
    assert parsed[1] == (1, 0, ["pillager", "zombie", "creeper"], "sword_food", "default")


def test_spatial_grid_maps_pillager_to_ranged_channel():
    grid = build_spatial_grid(
        None,
        [{"present": True, "isAlly": False, "kind": "pillager", "bow": 1, "dx": 0.0, "dz": -3.0, "health": 24.0}],
        self_yaw=0.0,
        grid_size=11,
    )
    assert grid.shape == (9, 11, 11)
    assert float(grid[6].sum()) == 1.0
    assert float(grid[5].sum()) == 0.0


def test_hazard_shaping_ego_grid_directional_awareness_non_farmable():
    import numpy as np

    obs = np.zeros(1818, dtype=np.float32)
    grid = np.zeros((9, 11, 11), dtype=np.float32)
    # Place cliff/water hazard 1 block behind the bot (row=6, col=5)
    grid[4, 6, 5] = 1.0
    obs[-9 * 11 * 11:] = grid.reshape(-1)

    # Pressing back (act[1]=2) into hazard behind: -0.08 step - 0.04 lip = -0.12
    b_into, _, _ = hazard_terrain_shaping(
        terrain_mode="cliff",
        in_water_prev=False,
        in_water_now=False,
        fall_damage=0.0,
        self_y=80.0,
        shield_blocked=False,
        obs=obs,
        act=[1, 2, 0, 0, 0, 0, 0, 0],
    )
    assert math.isclose(b_into, -0.12, rel_tol=1e-6)

    # Pressing forward (act[1]=1) away from hazard behind: -0.04 lip + 0.03 escape = -0.01 (net loop < 0)
    b_away, _, _ = hazard_terrain_shaping(
        terrain_mode="cliff",
        in_water_prev=False,
        in_water_now=False,
        fall_damage=0.0,
        self_y=80.0,
        shield_blocked=False,
        obs=obs,
        act=[1, 1, 0, 0, 0, 0, 0, 0],
    )
    assert math.isclose(b_away, -0.01, rel_tol=1e-6)
    assert b_into + b_away < 0.0


def test_spatial_nav_skip_zero_init_hotstart_and_directional_sectors(tmp_path):
    import numpy as np
    import torch
    from mc_rl.entity_pointer import RecurrentEntityPointerPolicy
    from mc_rl.train_shared_nvn import load_shared_policy, save_shared_policy

    base = RecurrentEntityPointerPolicy(
        hidden=128, heads=4, obs_v2=True, num_roles=2,
        self_equip_size=12, role_film=True, spatial_grid=11, spatial_nav_skip=False,
    ).eval()
    ckpt = tmp_path / "base.pt"
    save_shared_policy(base, ckpt, ego_centric=True)

    upgraded, _ = load_shared_policy(str(ckpt), spatial_grid=11, spatial_nav_skip=True)
    upgraded.eval()
    assert upgraded.use_spatial_nav_skip is True
    assert upgraded.spatial_nav_skip is not None

    obs = np.zeros(1818, dtype=np.float32)
    g_back = np.zeros((9, 11, 11), dtype=np.float32)
    g_back[0, :6, :] = 1.0
    g_back[4, 6:, :] = 1.0
    obs[-9 * 11 * 11:] = g_back.reshape(-1)

    with torch.no_grad():
        o_base = base.forward_obs(obs, max_entities=7)
        o_upg = upgraded.forward_obs(obs, max_entities=7)
    for lb, lu in zip(o_base.action_logits, o_upg.action_logits):
        assert torch.allclose(lb, lu, atol=1e-6)

    # Sector pooling strictly separates cliff_back from cliff_left
    g_left = np.zeros((9, 11, 11), dtype=np.float32)
    g_left[0, :, 5:] = 1.0
    g_left[4, :, :5] = 1.0
    sec_back = upgraded.spatial_nav_skip._sector_pool(torch.as_tensor(g_back))
    sec_left = upgraded.spatial_nav_skip._sector_pool(torch.as_tensor(g_left))
    assert float((sec_back - sec_left).abs().sum()) > 10.0

    # Exact left-right equivariance: mirroring cliff_left -> cliff_right swaps d_strf[L] <-> d_strf[R]
    torch.manual_seed(7)
    with torch.no_grad():
        upgraded.spatial_nav_skip.net[-1].weight.normal_(0.0, 0.5)
        upgraded.spatial_nav_skip.net[-1].bias.normal_(0.0, 0.2)
    g_right = np.flip(g_left, axis=-1).copy()
    with torch.no_grad():
        df_l, ds_l = upgraded.spatial_nav_skip(torch.as_tensor(g_left))
        df_r, ds_r = upgraded.spatial_nav_skip(torch.as_tensor(g_right))
    assert torch.allclose(df_l, df_r, atol=1e-6)
    assert torch.allclose(ds_l[:, [0, 2, 1]], ds_r, atol=1e-6)

    # Save & reload preserves spatial_nav_skip AND non-zero trained weights still leave flat/far obs bit-identical
    obs_flat = np.zeros(1818, dtype=np.float32)
    g_flat = np.zeros((9, 11, 11), dtype=np.float32)
    g_flat[0, :, :] = 1.0  # solid floor, ch4=0 everywhere
    # Also test a far hazard at row=10 (5 blocks away, outside ±2 gate): still strictly 0.0!
    g_far = g_flat.copy()
    g_far[4, 10, :] = 1.0
    obs_flat[-9 * 11 * 11:] = g_flat.reshape(-1)
    obs_far = obs_flat.copy()
    obs_far[-9 * 11 * 11:] = g_far.reshape(-1)
    with torch.no_grad():
        o_base_f = base.forward_obs(obs_flat, max_entities=7)
        o_upg_f = upgraded.forward_obs(obs_flat, max_entities=7)
        o_base_far = base.forward_obs(obs_far, max_entities=7)
        o_upg_far = upgraded.forward_obs(obs_far, max_entities=7)
        o_upg_b = upgraded.forward_obs(obs, max_entities=7)
    for lb, lu in zip(o_base_f.action_logits, o_upg_f.action_logits):
        assert torch.allclose(lb, lu, atol=1e-6)
    for lb, lu in zip(o_base_far.action_logits, o_upg_far.action_logits):
        assert torch.allclose(lb, lu, atol=1e-6)
    # Whereas on near cliff obs (ch4=1 within ±2), trained SpatialNavSkip DOES shift movement logits
    assert not torch.allclose(o_base.action_logits[0], o_upg_b.action_logits[0], atol=1e-3)

    out_ckpt = tmp_path / "upgraded.pt"
    save_shared_policy(upgraded, out_ckpt, ego_centric=True)
    reloaded, meta = load_shared_policy(str(out_ckpt))
    assert meta["spatial_nav_skip"] is True
    assert reloaded.use_spatial_nav_skip is True


