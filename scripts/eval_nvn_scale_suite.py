#!/usr/bin/env python3
"""Evaluate full-team multi-learner (1v2..4v4) policies across 4 parallel shards.

Supports both:
- A single shared-weight policy (``--policy path/to/policy.pt``) deployed on
  every A-team slot (A1..A4), and
- Alternating role-pair deployment (``--a1 a1.pt --a2 a2.pt``) where odd A
  slots run ``a1`` (flanker) and even A slots run ``a2`` (shield-tank).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rl" / "src"))

import numpy as np
import torch
from mc_rl.entity_pointer import RecurrentEntityPointerPolicy
from mc_rl.nvn_multi_env import NvnMultiEnv

ID1 = torch.tensor([1.0, 0.0])
ID2 = torch.tensor([0.0, 1.0])


def wait_ports(ports: list[int], timeout: float = 180.0) -> None:
    end = time.time() + timeout
    while time.time() < end:
        ok = True
        for p in ports:
            with socket.socket() as s:
                s.settimeout(0.5)
                if s.connect_ex(("127.0.0.1", p)) != 0:
                    ok = False
                    break
        if ok:
            return
        time.sleep(1.0)
    raise SystemExit(f"timeout waiting for ports {ports}")


def load_policy(path: str) -> tuple[RecurrentEntityPointerPolicy, dict]:
    ck = torch.load(path, map_location="cpu")
    sg = int(ck.get("spatial_grid", 0))
    sc = int(ck.get("spatial_channels", 9)) if sg > 0 else 0
    model = RecurrentEntityPointerPolicy(
        hidden=int(ck.get("hidden", 128)),
        heads=4,
        obs_v2=True,
        identity_size=int(ck.get("identity_size", 0)),
        a2_adapter=bool(ck.get("a2_adapter", False)),
        num_roles=int(ck.get("num_roles", 0)),
        self_equip_size=int(ck.get("self_equip_size", 0)),
        role_film=bool(ck.get("role_film", False)),
        spatial_grid=sg,
        spatial_channels=sc if sg > 0 else 9,
        spatial_nav_skip=bool(ck.get("spatial_nav_skip", False)),
    ).eval()
    model.load_state_dict(ck.get("state_dict", ck), strict=False)
    return model, ck


def eval_scale_suite(
    *,
    name: str,
    port: int,
    a_size: int,
    b_players: int,
    b_mobs: list[str],
    episodes: int,
    seed: int,
    policy_path: str | None = None,
    a1_path: str | None = None,
    a2_path: str | None = None,
    b_behavior: str = "standard",
    a_gear: str = "default",
    b_gear: str = "default",
    terrain_mode: str = "flat",
    init_a_hp: int | None = None,
    shield_mode: str = "off",
    random_sides: bool = True,
    out_path: Path,
) -> dict:
    if policy_path:
        shared, meta = load_policy(policy_path)
        ego = bool(meta.get("ego_centric", True))
        se_size = int(meta.get("self_equip_size", 0))
        sg_size = int(meta.get("spatial_grid", 0))
        use_self_equip = se_size > 0
        models = {f"A{i}": (shared, None) for i in range(1, a_size + 1)}
    else:
        assert a1_path and a2_path
        m1, meta1 = load_policy(a1_path)
        m2, meta2 = load_policy(a2_path)
        ego = bool(meta1.get("ego_centric", True) or meta2.get("ego_centric", True))
        se_size = max(int(meta1.get("self_equip_size", 0)), int(meta2.get("self_equip_size", 0)))
        sg_size = max(int(meta1.get("spatial_grid", 0)), int(meta2.get("spatial_grid", 0)))
        use_self_equip = se_size > 0
        models = {}
        for i in range(1, a_size + 1):
            use_a2 = (i % 2 == 0)
            m = m2 if use_a2 else m1
            ident = (ID2 if use_a2 else ID1) if m.identity_proj is not None else None
            models[f"A{i}"] = (m, ident)

    a_keys = [f"A{i}" for i in range(1, a_size + 1)]
    env = NvnMultiEnv(
        port=port,
        sizes={"A": a_size, "B": max(1, b_players + len(b_mobs))},
        ego_centric=ego,
        self_equip=use_self_equip,
        self_equip_size=se_size,
        spatial_grid=sg_size,
    )
    w = l = d = 0
    rows = []
    act_counts = {
        "total": 0, "back": 0, "strafe": 0, "shield": 0, "jump": 0, "sprint": 0, "use": 0,
        "surrounded": 0, "in_water": 0, "shield_blocked": 0,
    }
    fall_drop_eps = 0
    total_fall_damage = 0.0
    per_bot_stats = {
        k: {
            "steps": 0, "shld": 0, "bck": 0, "strf": 0, "jmp": 0, "spr": 0, "use": 0,
            "surrounded": 0, "r0_sum": 0.0, "dist_sum": 0.0, "dmg_taken": 0.0,
        }
        for k in a_keys
    }
    bot_gear: dict[str, str] = {}
    eff_a_gear = a_gear
    if "+" in a_gear:
        parts = [g.strip() for g in a_gear.split("+") if g.strip()]
        for idx_k, ak in enumerate(a_keys):
            bot_gear[ak] = parts[idx_k % len(parts)]
        eff_a_gear = "default"
    try:
        for ep in range(episodes):
            ep_seed = seed + ep
            opts = {
                "sizes": {"A": a_size, "B": int(b_players)},
                "bMobs": list(b_mobs),
                "controllers": {k: "learner" for k in a_keys},
                "bBehavior": b_behavior,
                "aGear": eff_a_gear,
                "bGear": b_gear,
                **({"botGear": bot_gear} if bot_gear else {}),
                **({"terrainMode": terrain_mode, "terrainSeed": ep_seed} if terrain_mode != "flat" else {}),
                **({"healths": {k: int(init_a_hp) for k in a_keys}} if init_a_hp is not None else {}),
                "shieldMode": shield_mode,
                "distance": 3.5 if not b_mobs else 4.0,
                "randomSides": bool(random_sides),
                "teamTermination": True,
            }
            obs_map, info = env.reset(seed=ep_seed, options=opts)
            hiddens = {k: models[k][0].zero_hidden(1) for k in a_keys}
            dealt_ep = 0.0
            taken_ep = 0.0
            fall_dmg_ep = 0.0
            fell_drop_ep = False
            water_steps_ep = 0
            shield_blocked_ep = 0
            for t in range(240):
                dead_map = info.get("dead", {}) or {}
                living_a_before = [k for k in a_keys if not dead_map.get(k)]
                act_map = {}
                with torch.no_grad():
                    for k in a_keys:
                        if dead_map.get(k):
                            act_map[k] = np.zeros(8, dtype=np.int64)
                            continue
                        m, ident = models[k]
                        aa, _, _, h_next = m.act(
                            obs_map[k], max_entities=7, hidden=hiddens[k],
                            deterministic=True, identity=ident,
                        )
                        anp = aa.numpy()
                        act_map[k] = anp
                        hiddens[k] = h_next
                        act_counts["total"] += 1
                        if anp[1] == 2: act_counts["back"] += 1
                        if anp[2] != 0: act_counts["strafe"] += 1
                        if anp[4] == 1: act_counts["shield"] += 1
                        if anp[5] == 1: act_counts["jump"] += 1
                        if anp[6] == 1: act_counts["sprint"] += 1
                        if anp[7] == 1: act_counts["use"] += 1
                        ps = per_bot_stats[k]
                        ps["steps"] += 1
                        if anp[4] == 1: ps["shld"] += 1
                        if anp[1] == 2: ps["bck"] += 1
                        if anp[2] != 0: ps["strf"] += 1
                        if anp[5] == 1: ps["jmp"] += 1
                        if anp[6] == 1: ps["spr"] += 1
                        if anp[7] == 1: ps["use"] += 1
                        if m.last_role_probs is not None:
                            ps["r0_sum"] += float(m.last_role_probs.reshape(-1)[0])
                        # Nearest living enemy distance from obs slot[8]*16 & surrounded check (>=2 enemies within 3.5 blocks)
                        o_slots = np.asarray(obs_map[k][7:7 + 7 * 23], dtype=np.float32).reshape(7, 23)
                        em = (o_slots[:, 0] > 0.5) & (o_slots[:, 2] < 0.5)
                        if np.any(em):
                            enemy_dists = o_slots[em, 8] * 16.0
                            ps["dist_sum"] += float(enemy_dists.min())
                            if int(np.sum(enemy_dists <= 3.5)) >= 2:
                                act_counts["surrounded"] += 1
                                ps["surrounded"] += 1
                obs_map, _, term, trunc, info = env.step(act_map)
                dmg_map = info.get("damageByBot") or {}
                in_water_map = info.get("inWaterByBot") or {}
                fall_dmg_map = info.get("fallDamageByBot") or {}
                shield_blk_map = info.get("shieldBlockedByBot") or {}
                self_y_map = info.get("selfYByBot") or {}
                for k in a_keys:
                    per_bot_stats[k]["dmg_taken"] += float(dmg_map.get(k, 0.0))
                for k in living_a_before:
                    in_w = bool(in_water_map.get(k, info.get("inWater") if k == "A1" else False))
                    sh_blk = bool(shield_blk_map.get(k, info.get("shieldBlocked") if k == "A1" else False))
                    f_dmg = float(fall_dmg_map.get(k, info.get("fallDamage", 0.0) if k == "A1" else 0.0))
                    sy = float(self_y_map.get(k, info.get("selfY", 80.0) if k == "A1" else 80.0))
                    if in_w:
                        act_counts["in_water"] += 1
                        water_steps_ep += 1
                    if sh_blk:
                        act_counts["shield_blocked"] += 1
                        shield_blocked_ep += 1
                    if f_dmg > 0.0:
                        fall_dmg_ep += f_dmg
                    if sy < 76.5:
                        fell_drop_ep = True
                dealt_ep += float(info.get("damageEnemies", 0.0))
                taken_ep += float(info.get("damageSelf", 0.0)) + float(info.get("damageAlly", 0.0))
                if term or trunc:
                    break
            if fell_drop_ep:
                fall_drop_eps += 1
            total_fall_damage += fall_dmg_ep
            if info.get("won"):
                w += 1
            elif info.get("lost"):
                l += 1
            else:
                d += 1
            rows.append({
                "episode": ep, "steps": t + 1,
                "won": bool(info.get("won")), "lost": bool(info.get("lost")),
                "timeout": bool(info.get("timeout")),
                "damage_dealt": round(dealt_ep, 2), "damage_taken": round(taken_ep, 2),
                "fell_drop": bool(fell_drop_ep),
                "fall_damage": round(fall_dmg_ep, 2),
                "water_steps": int(water_steps_ep),
                "shield_blocked_steps": int(shield_blocked_ep),
            })
    finally:
        env.close()

    tot_a = max(act_counts["total"], 1)
    res = {
        "name": name, "a_size": a_size, "learners": a_size,
        "b_players": b_players, "b_mobs": b_mobs, "b_behavior": b_behavior,
        "a_gear": a_gear, "b_gear": b_gear,
        "terrain_mode": terrain_mode, "shield_mode": shield_mode,
        "episodes": episodes, "wins": w, "losses": l, "draws": d,
        "win_rate": round(w / max(episodes, 1), 4),
        "avg_steps": round(sum(r["steps"] for r in rows) / max(len(rows), 1), 1),
        "avg_damage_dealt": round(sum(r["damage_dealt"] for r in rows) / max(len(rows), 1), 2),
        "avg_damage_taken": round(sum(r["damage_taken"] for r in rows) / max(len(rows), 1), 2),
        "fall_drop_rate": round(fall_drop_eps / max(episodes, 1), 4),
        "avg_fall_damage": round(total_fall_damage / max(episodes, 1), 2),
        "water_step_rate": round(act_counts["in_water"] / tot_a, 4),
        "shield_block_rate": round(act_counts["shield_blocked"] / tot_a, 4),
        "surrounded_rate": round(act_counts["surrounded"] / tot_a, 3),
        "tactics": {
            "back": round(act_counts["back"] / tot_a, 3),
            "strafe": round(act_counts["strafe"] / tot_a, 3),
            "shield": round(act_counts["shield"] / tot_a, 3),
            "jump": round(act_counts["jump"] / tot_a, 3),
            "sprint": round(act_counts["sprint"] / tot_a, 3),
            "use": round(act_counts["use"] / tot_a, 3),
        },
        "per_bot": {
            k: {
                "gear": bot_gear.get(k, eff_a_gear),
                "r0": round(ps["r0_sum"] / max(ps["steps"], 1), 3),
                "shld": round(ps["shld"] / max(ps["steps"], 1), 3),
                "bck": round(ps["bck"] / max(ps["steps"], 1), 3),
                "strf": round(ps["strf"] / max(ps["steps"], 1), 3),
                "surrounded": round(ps["surrounded"] / max(ps["steps"], 1), 3),
                "avg_dist": round(ps["dist_sum"] / max(ps["steps"], 1), 2),
                "avg_taken": round(ps["dmg_taken"] / max(episodes, 1), 2),
            }
            for k, ps in per_bot_stats.items()
        },
        "seed_start": seed, "rows": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}), flush=True)
    return res


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="")
    p.add_argument("--a1", default="")
    p.add_argument("--a2", default="")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument(
        "--preset", "--suite", dest="preset",
        choices=("scale", "asymmetric", "gear", "role", "solo_pack", "terrain_sustain", "hazard_terrain"),
        default="scale",
    )
    p.add_argument("--shield-mode", choices=("off", "live"), default="off")
    p.add_argument("--random-sides", action="store_true", default=True)
    p.add_argument("--skip-existing", action="store_true", help="Reuse existing per-suite JSON files if already present")
    p.add_argument("--ports", default="8930,8931,8932,8933")
    p.add_argument("--out-dir", default="")
    p.add_argument("--out", default="", help="Optional summary JSON path (auto-derives per-suite dir if --out-dir omitted)")
    a = p.parse_args()

    if not a.out_dir and not a.out:
        p.error("one of --out-dir or --out is required")
    summary_out_path = Path(a.out) if a.out else None
    out_dir = Path(a.out_dir) if a.out_dir else (summary_out_path.parent / summary_out_path.stem)

    ports = [int(x.strip()) for x in a.ports.split(",") if x.strip()]
    wait_ports(ports, timeout=180.0)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("SCALE EVAL CLUSTER READY", ports, flush=True)

    if a.preset == "hazard_terrain":
        # Fixed 1900000+ seed range: Phase 5 open cliffs, deep riverbanks, and outpost slopes with pillagers.
        # Extended tuple: (name, a_sz, b_players, b_mobs, b_beh, a_gear, b_gear, seed, terrain_mode, init_a_hp)
        suites = [
            ("cliff_1v2_sword_z_sk", 1, 0, ["zombie", "skeleton"], "standard", "sword", "default", 1900000, "cliff", None),
            ("cliff_1v2_stone_pillager_z", 1, 0, ["pillager", "zombie"], "standard", "stone_noshield", "default", 1901000, "cliff", None),
            ("cliff_1v3_sword_pack", 1, 0, ["zombie", "zombie", "skeleton"], "standard", "sword", "default", 1902000, "cliff", None),
            ("river_1v2_sword_z_sk", 1, 0, ["zombie", "skeleton"], "standard", "sword", "default", 1903000, "riverbank", None),
            ("river_1v2_stone_pillager_z", 1, 0, ["pillager", "zombie"], "standard", "stone_noshield", "default", 1904000, "riverbank", None),
            ("river_1v3_stone_food", 1, 0, ["zombie", "zombie", "skeleton"], "standard", "stone_food", "default", 1905000, "riverbank", 12),
            ("outpost_1v2_stone_pillagers", 1, 0, ["pillager", "pillager"], "standard", "stone_noshield", "default", 1906000, "outpost_slope", None),
            ("outpost_1v3_sword_mixed", 1, 0, ["pillager", "zombie", "creeper"], "standard", "sword_food", "default", 1907000, "outpost_slope", None),
        ]
    elif a.preset == "terrain_sustain":
        # Fixed 1800000+ seed range: micro wilderness terrain, cave corridors, and low-HP food sustain.
        # Extended tuple: (name, a_sz, b_players, b_mobs, b_beh, a_gear, b_gear, seed, terrain_mode, init_a_hp)
        suites = [
            ("micro_1v2_sword_z_sk", 1, 0, ["zombie", "skeleton"], "standard", "sword", "default", 1800000, "micro", None),
            ("micro_1v3_sword_pack", 1, 0, ["zombie", "zombie", "skeleton"], "standard", "sword", "default", 1801000, "micro", None),
            ("micro_1v3_stone_pack", 1, 0, ["zombie", "spider", "skeleton"], "standard", "stone_noshield", "default", 1802000, "micro", None),
            ("micro_1v2_wood_z2", 1, 0, ["zombie", "zombie"], "standard", "none", "default", 1803000, "micro", None),
            ("cave_1v2_stone_z_sk", 1, 0, ["zombie", "skeleton"], "standard", "stone_noshield", "default", 1804000, "cave", None),
            ("cave_1v3_sword_pack", 1, 0, ["zombie", "zombie", "skeleton"], "standard", "sword", "default", 1805000, "cave", None),
            ("micro_1v3_stone_food_lowhp", 1, 0, ["zombie", "zombie", "skeleton"], "standard", "stone_food", "default", 1806000, "micro", 12),
            ("micro_1v3_sword_food_lowhp", 1, 0, ["zombie", "zombie", "skeleton"], "standard", "sword_food", "default", 1807000, "micro", 10),
        ]
    elif a.preset == "solo_pack":
        # Fixed 1700000+ seed range (distinct from role=1600000+, gear=1500000+, asymmetric=1400000+, scale=1300000+)
        suites = [
            ("1v2_sword_noshield_z_sk", 1, 0, ["zombie", "skeleton"], "standard", "sword", "default", 1700000),
            ("1v3_sword_noshield_pack", 1, 0, ["zombie", "zombie", "skeleton"], "standard", "sword", "default", 1701000),
            ("1v2_stone_noshield_z2", 1, 0, ["zombie", "zombie"], "standard", "stone_noshield", "default", 1702000),
            ("1v3_stone_noshield_pack", 1, 0, ["zombie", "spider", "skeleton"], "standard", "stone_noshield", "default", 1703000),
            ("1v2_wood_noshield_z2", 1, 0, ["zombie", "zombie"], "standard", "none", "default", 1704000),
            ("1v2_stone_creeper_zombie", 1, 0, ["creeper", "zombie"], "standard", "stone_noshield", "default", 1705000),
            ("1v4_sword_noshield_horde", 1, 0, ["zombie", "zombie", "zombie", "spider"], "standard", "sword", "default", 1706000),
            ("1v2_bare_noshield_z2", 1, 0, ["zombie", "zombie"], "standard", "bare", "default", 1707000),
        ]
    elif a.preset == "role":
        suites = [
            ("role_A1tank_A2dps_vs_2sword_pvp", 2, 2, [], "standard", "tank+glass_dps", "sword", 1608000),
            ("role_A1dps_A2tank_vs_2sword_pvp_SWAP", 2, 2, [], "standard", "glass_dps+tank", "sword", 1609000),
            ("role_A1tank_A2dps_vs_2default_pvp", 2, 2, [], "standard", "tank+glass_dps", "default", 1610000),
            ("role_A1tank_A2dps_vs_2iron_pvp", 2, 2, [], "standard", "tank+glass_dps", "iron", 1605000),
            ("role_A1tank_A2dps_vs_hoglin", 2, 0, ["hoglin"], "standard", "tank+glass_dps", "default", 1611000),
            ("role_A1tank_A2dps_vs_vindicator", 2, 0, ["vindicator"], "standard", "tank+glass_dps", "default", 1612000),
            ("role_A1tank_A2dps_vs_brute", 2, 0, ["piglin_brute"], "standard", "tank+glass_dps", "default", 1602000),
            ("role_A1dps_A2tank_vs_brute_SWAP", 2, 0, ["piglin_brute"], "standard", "glass_dps+tank", "default", 1603000),
            ("role_A1tank_A2dps_vs_ravager", 2, 0, ["ravager"], "standard", "tank+glass_dps", "default", 1600000),
            ("role_A1dps_A2tank_vs_ravager_SWAP", 2, 0, ["ravager"], "standard", "glass_dps+tank", "default", 1601000),
            ("2v2_default_retention", 2, 2, [], "standard", "default", "default", 1606000),
            ("2v2_sword_retention", 2, 2, [], "standard", "sword", "sword", 1607000),
        ]
    elif a.preset == "gear":
        suites = [
            ("1v1_sword_noshield", 1, 1, [], "standard", "sword", "sword", 1500000),
            ("2v2_sword_noshield", 2, 2, [], "standard", "sword", "sword", 1501000),
            ("2v2_iron_noshield", 2, 2, [], "standard", "iron_noshield", "iron_noshield", 1502000),
            ("2v2_bare_noshield", 2, 2, [], "standard", "bare", "bare", 1503000),
            ("1v1_bare_noshield", 1, 1, [], "standard", "bare", "bare", 1504000),
            ("2v2_default_shielded", 2, 2, [], "standard", "default", "default", 1505000),
            ("3v3_default_shielded", 3, 3, [], "standard", "default", "default", 1506000),
            ("2v2_sword_vs_2mob", 2, 0, ["zombie", "skeleton"], "standard", "sword", "default", 1507000),
        ]
    elif a.preset == "asymmetric":
        suites = [
            ("1v1_standard_full", 1, 1, [], "standard", "default", "default", 1400000),
            ("1v1_aggressive_heldout", 1, 1, [], "aggressive", "default", "default", 1401000),
            ("1v2_standard_full", 1, 2, [], "standard", "default", "default", 1402000),
            ("2v3_standard_full", 2, 3, [], "standard", "default", "default", 1403000),
            ("1v3_standard_full", 1, 3, [], "standard", "default", "default", 1404000),
            ("1v2_mobs_zombie_skeleton", 1, 0, ["zombie", "skeleton"], "standard", "default", "default", 1405000),
            ("1v3_mobs_pack", 1, 0, ["zombie", "zombie", "skeleton"], "standard", "default", "default", 1406000),
            ("2v3_player_2mob", 2, 1, ["zombie", "skeleton"], "standard", "default", "default", 1407000),
        ]
    else:
        suites = [
            ("2v2_standard_full", 2, 2, [], "standard", "default", "default", 1300000),
            ("3v3_standard_full", 3, 3, [], "standard", "default", "default", 1301000),
            ("4v4_standard_full", 4, 4, [], "standard", "default", "default", 1302000),
            ("3v3_aggressive_heldout_full", 3, 3, [], "aggressive", "default", "default", 1303000),
            ("4v4_fair_iron_full", 4, 4, [], "standard", "iron", "iron", 1304000),
            ("3v3_player_2mob_full", 3, 1, ["zombie", "skeleton"], "standard", "default", "default", 1305000),
            ("2v2_aggressive_heldout_full", 2, 2, [], "aggressive", "default", "default", 1306000),
            ("2v2_fair_iron_full", 2, 2, [], "standard", "iron", "iron", 1307000),
        ]

    summary = []
    pending = []
    for item in suites:
        name = item[0]
        out_path = out_dir / f"{name}-{a.episodes}.json"
        if a.skip_existing and out_path.exists():
            r = json.loads(out_path.read_text())
            summary.append({k: v for k, v in r.items() if k != "rows"})
            print("REUSED", name, r.get("win_rate"), flush=True)
        else:
            pending.append(item)

    for start in range(0, len(pending), len(ports)):
        wave = pending[start:start + len(ports)]
        with ThreadPoolExecutor(max_workers=len(wave)) as ex:
            futs = []
            for i, item in enumerate(wave):
                name, asz, bp, bm, beh, ag, bg, sd = item[:8]
                tmode = item[8] if len(item) > 8 else "flat"
                ihp = item[9] if len(item) > 9 else None
                futs.append(
                    ex.submit(
                        eval_scale_suite,
                        name=name, port=ports[i], a_size=asz, b_players=bp, b_mobs=bm,
                        episodes=a.episodes, seed=sd,
                        policy_path=a.policy or None, a1_path=a.a1 or None, a2_path=a.a2 or None,
                        b_behavior=beh, a_gear=ag, b_gear=bg,
                        terrain_mode=tmode, init_a_hp=ihp,
                        shield_mode=a.shield_mode, random_sides=a.random_sides,
                        out_path=out_dir / f"{name}-{a.episodes}.json",
                    )
                )
            for f in futs:
                r = f.result()
                summary.append({k: v for k, v in r.items() if k != "rows"})

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if summary_out_path is not None:
        summary_out_path.parent.mkdir(parents=True, exist_ok=True)
        summary_out_path.write_text(json.dumps(summary, indent=2))
    tot_eps = sum(int(r.get("episodes", 0)) for r in summary)
    tot_wins = sum(int(r.get("wins", 0)) for r in summary)
    tot_losses = sum(int(r.get("losses", 0)) for r in summary)
    tot_draws = sum(int(r.get("draws", 0)) for r in summary)
    if tot_eps > 0:
        avg_fall_drop = sum(float(r.get("fall_drop_rate", 0.0)) * int(r.get("episodes", 0)) for r in summary) / tot_eps
        avg_fall_dmg = sum(float(r.get("avg_fall_damage", 0.0)) * int(r.get("episodes", 0)) for r in summary) / tot_eps
        avg_water = sum(float(r.get("water_step_rate", 0.0)) * int(r.get("episodes", 0)) for r in summary) / tot_eps
        avg_sblk = sum(float(r.get("shield_block_rate", 0.0)) * int(r.get("episodes", 0)) for r in summary) / tot_eps
        print(
            f"SUMMARY preset={a.preset} shield={a.shield_mode} "
            f"W/L/D={tot_wins}/{tot_losses}/{tot_draws} ({tot_wins / tot_eps:.4f}) "
            f"fall_drop={avg_fall_drop:.4f} fall_dmg={avg_fall_dmg:.2f} "
            f"water={avg_water:.4f} shield_blk={avg_sblk:.4f}",
            flush=True,
        )
    print("ALL_SCALE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
