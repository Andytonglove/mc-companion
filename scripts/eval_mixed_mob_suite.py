#!/usr/bin/env python3
"""Evaluate multi-learner (A1+A2) policies on unified NvN mob & player+mob suites.

Uses the unified ``tools/nvn-bridge.mjs`` across 4 parallel shards (8930..8933)
with ``--random-sides``, reporting W/L/D, avg steps, and team damage dealt/taken.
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

import torch
from mc_rl.eval_league_independent import ID1, ID2, load
from mc_rl.nvn_dual_env import NvnDualEnv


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


def eval_mixed_suite(
    *,
    name: str,
    port: int,
    a1_path: str,
    a2_path: str,
    b_players: int,
    b_mobs: list[str],
    episodes: int,
    seed: int,
    b_behavior: str = "standard",
    a_gear: str = "default",
    b_gear: str = "default",
    distance: float = 4.0,
    out_path: Path,
) -> dict:
    m1, ego1 = load(a1_path)
    m2, ego2 = load(a2_path)
    A = [m1, m2]
    ego = bool(ego1 or ego2)
    env = NvnDualEnv(port=port, sizes={"A": 2, "B": max(1, b_players + len(b_mobs))}, ego_centric=ego)
    w = l = d = 0
    rows = []
    try:
        for ep in range(episodes):
            opts = {
                "sizes": {"A": 2, "B": int(b_players)},
                "bMobs": list(b_mobs),
                "controllers": {"A1": "learner", "A2": "learner"},
                "bBehavior": b_behavior,
                "aGear": a_gear,
                "bGear": b_gear,
                "distance": float(distance),
                "randomSides": True,
                "teamTermination": True,
            }
            obs, _ = env.reset(seed=seed + ep, options=opts)
            hA = [m.zero_hidden(1) for m in A]
            dealt_ep = 0.0
            taken_ep = 0.0
            for t in range(240):
                with torch.no_grad():
                    acts = []
                    for s, ident in enumerate((ID1, ID2)):
                        aa, _, _, ha = A[s].act(obs[s], max_entities=7, hidden=hA[s], deterministic=True, identity=ident)
                        acts.append(aa.numpy()); hA[s] = ha
                obs, _, term, trunc, info = env.step(acts)
                dealt_ep += float(info.get("damageEnemies", 0.0))
                taken_ep += float(info.get("damageSelf", 0.0)) + float(info.get("damageAlly", 0.0))
                if term or trunc:
                    break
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
            })
    finally:
        env.close()
    res = {
        "name": name, "learners": 2, "b_players": b_players, "b_mobs": b_mobs,
        "episodes": episodes, "wins": w, "losses": l, "draws": d,
        "win_rate": round(w / max(episodes, 1), 4),
        "avg_steps": round(sum(r["steps"] for r in rows) / max(len(rows), 1), 1),
        "avg_damage_dealt": round(sum(r["damage_dealt"] for r in rows) / max(len(rows), 1), 2),
        "avg_damage_taken": round(sum(r["damage_taken"] for r in rows) / max(len(rows), 1), 2),
        "seed_start": seed, "rows": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}), flush=True)
    return res


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--a1", default=str(ROOT / "artifacts/nvn-ctde-tactical-v1/a1.pt"))
    p.add_argument("--a2", default=str(ROOT / "artifacts/nvn-ctde-tactical-v1/a2.pt"))
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--ports", default="8930,8931,8932,8933")
    p.add_argument("--out-dir", default=str(ROOT / "rl/runs/nvn-ego/mixed-mob-eval-50"))
    a = p.parse_args()

    ports = [int(x.strip()) for x in a.ports.split(",") if x.strip()]
    wait_ports(ports, timeout=180.0)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("MIXED MOB EVAL CLUSTER READY", ports, flush=True)

    suites = [
        ("2v2_2zombie", 0, ["zombie", "zombie"], 1200000),
        ("2v2_zombie_skeleton", 0, ["zombie", "skeleton"], 1201000),
        ("2v2_zombie_creeper", 0, ["zombie", "creeper"], 1202000),
        ("2v2_player_zombie", 1, ["zombie"], 1203000),
        ("2v2_player_skeleton", 1, ["skeleton"], 1204000),
        ("2v3_player_zombie_skeleton", 1, ["zombie", "skeleton"], 1205000),
        ("2v3_2player_zombie", 2, ["zombie"], 1206000),
        ("2v2_zombie_spider", 0, ["zombie", "spider"], 1207000),
    ]

    summary = []
    # Run in waves matching available ports
    for start in range(0, len(suites), len(ports)):
        wave = suites[start:start + len(ports)]
        with ThreadPoolExecutor(max_workers=len(wave)) as ex:
            futs = [
                ex.submit(
                    eval_mixed_suite,
                    name=name, port=ports[i], a1_path=a.a1, a2_path=a.a2,
                    b_players=bp, b_mobs=bm, episodes=a.episodes, seed=sd,
                    out_path=out_dir / f"{name}-{a.episodes}.json",
                )
                for i, (name, bp, bm, sd) in enumerate(wave)
            ]
            for f in futs:
                r = f.result()
                summary.append({k: v for k, v in r.items() if k != "rows"})

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("ALL_MIXED_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
