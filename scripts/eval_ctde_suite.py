#!/usr/bin/env python3
"""Run parallel 50-seed evaluation suites across 4 nvn-bridge shards (8930..8933).

Reports W/L/D, average episode length, and average A-team damage dealt/taken
per README's evaluation contract.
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
from mc_rl.nvn_league_env import NvnLeagueEnv
from mc_rl.nvn_target_env import NvnTargetEnv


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


def eval_vs_scripted(
    *,
    name: str,
    port: int,
    a1_path: str,
    a2_path: str,
    episodes: int,
    seed: int,
    b_behavior: str = "standard",
    a_gear: str = "default",
    b_gear: str = "default",
    out_path: Path,
) -> dict:
    m1, ego1 = load(a1_path)
    m2, ego2 = load(a2_path)
    A = [m1, m2]
    ego = bool(ego1 or ego2)
    env = NvnDualEnv(port=port, sizes={"A": 2, "B": 2}, ego_centric=ego)
    w = l = d = 0
    rows = []
    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep, options={
                "sizes": {"A": 2, "B": 2},
                "controllers": {"A1": "learner", "A2": "learner"},
                "bBehavior": b_behavior,
                "aGear": a_gear,
                "bGear": b_gear,
                "distance": 3.5,
                "randomSides": True,
                "teamTermination": True,
            })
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
        "name": name, "episodes": episodes, "wins": w, "losses": l, "draws": d,
        "win_rate": round(w / max(episodes, 1), 4),
        "avg_steps": round(sum(r["steps"] for r in rows) / max(len(rows), 1), 1),
        "avg_damage_dealt": round(sum(r["damage_dealt"] for r in rows) / max(len(rows), 1), 2),
        "avg_damage_taken": round(sum(r["damage_taken"] for r in rows) / max(len(rows), 1), 2),
        "seed_start": seed, "b_behavior": b_behavior, "a_gear": a_gear, "b_gear": b_gear,
        "rows": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}), flush=True)
    return res


def eval_vs_anchor(
    *,
    name: str,
    port: int,
    a1_path: str,
    a2_path: str,
    b_path: str,
    episodes: int,
    seed: int,
    out_path: Path,
) -> dict:
    m1, ego1 = load(a1_path)
    m2, ego2 = load(a2_path)
    B, egoB = load(b_path)
    A = [m1, m2]
    ego = bool(ego1 or ego2 or egoB)
    env = NvnLeagueEnv(port=port, ego_centric=ego)
    w = l = d = 0
    rows = []
    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep, options={
                "sizes": {"A": 2, "B": 2},
                "controllers": {"A1": "learner", "A2": "learner", "B1": "learner", "B2": "learner"},
                "teamTermination": True, "cooperationReward": True, "randomSides": True,
            })
            hA = [m.zero_hidden(1) for m in A]
            hB = [B.zero_hidden(1), B.zero_hidden(1)]
            dealt_ep = 0.0
            taken_ep = 0.0
            for t in range(240):
                with torch.no_grad():
                    bacts = []
                    for s, ident in enumerate((ID1, ID2)):
                        ba, _, _, hb = B.act(obs[2 + s], max_entities=7, hidden=hB[s], deterministic=True, identity=ident)
                        bacts.append(ba.numpy()); hB[s] = hb
                    acts = []
                    for s, ident in enumerate((ID1, ID2)):
                        aa, _, _, ha = A[s].act(obs[s], max_entities=7, hidden=hA[s], deterministic=True, identity=ident)
                        acts.append(aa.numpy()); hA[s] = ha
                obs, _, term, trunc, info = env.step([acts[0], acts[1], bacts[0], bacts[1]])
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
        "name": name, "episodes": episodes, "wins": w, "losses": l, "draws": d,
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


def eval_3v3_single_learner(
    *,
    name: str,
    port: int,
    a1_path: str,
    episodes: int,
    seed: int,
    out_path: Path,
) -> dict:
    m1, ego1 = load(a1_path)
    sizes = {"A": 3, "B": 3}
    env = NvnTargetEnv(port=port, sizes=sizes, obs_v2=True, ego_centric=ego1)
    w = l = d = 0
    rows = []
    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep, options={
                "sizes": sizes, "bBehavior": "standard", "bGear": "default", "aGear": "default",
                "distance": 3.5, "randomSides": True, "teamTermination": True,
            })
            hid = m1.zero_hidden(1)
            dealt_ep = 0.0
            taken_ep = 0.0
            for t in range(240):
                with torch.no_grad():
                    act, _, _, hid = m1.act(obs, max_entities=7, hidden=hid, deterministic=True, identity=ID1)
                obs, _, term, trunc, info = env.step(act.numpy())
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
        "name": name, "episodes": episodes, "wins": w, "losses": l, "draws": d,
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
    p.add_argument("--a1", required=True)
    p.add_argument("--a2", required=True)
    p.add_argument("--anchor", required=True)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ports = [8930, 8931, 8932, 8933]
    wait_ports(ports, timeout=180.0)
    print("EVAL CLUSTER READY", ports, flush=True)

    # Wave 1: 4 x 50 games in parallel for the scaled CTDE checkpoint
    wave1 = [
        lambda: eval_vs_scripted(
            name="ctde20k_vs_standard", port=8930, a1_path=a.a1, a2_path=a.a2,
            episodes=a.episodes, seed=995000, b_behavior="standard",
            out_path=out_dir / "ctde20k-vs-standard-50.json",
        ),
        lambda: eval_vs_anchor(
            name="ctde20k_vs_anchor", port=8931, a1_path=a.a1, a2_path=a.a2, b_path=a.anchor,
            episodes=a.episodes, seed=995000,
            out_path=out_dir / "ctde20k-vs-anchor-50.json",
        ),
        lambda: eval_vs_scripted(
            name="ctde20k_vs_aggressive_heldout", port=8932, a1_path=a.a1, a2_path=a.a2,
            episodes=a.episodes, seed=996000, b_behavior="aggressive",
            out_path=out_dir / "ctde20k-vs-aggressive-50.json",
        ),
        lambda: eval_vs_scripted(
            name="ctde20k_vs_focus_heldout", port=8933, a1_path=a.a1, a2_path=a.a2,
            episodes=a.episodes, seed=997000, b_behavior="focus",
            out_path=out_dir / "ctde20k-vs-focus-50.json",
        ),
    ]
    # Wave 2: 4 x 50 games in parallel (fair iron, anchor held-out controls, 3v3 full 20HP)
    wave2 = [
        lambda: eval_vs_scripted(
            name="ctde20k_vs_standard_fair_iron", port=8930, a1_path=a.a1, a2_path=a.a2,
            episodes=a.episodes, seed=998000, b_behavior="standard", a_gear="iron", b_gear="iron",
            out_path=out_dir / "ctde20k-vs-iron-50.json",
        ),
        lambda: eval_vs_scripted(
            name="anchor_vs_aggressive_heldout", port=8931, a1_path=a.anchor, a2_path=a.anchor,
            episodes=a.episodes, seed=996000, b_behavior="aggressive",
            out_path=out_dir / "anchor-vs-aggressive-50.json",
        ),
        lambda: eval_vs_scripted(
            name="anchor_vs_focus_heldout", port=8932, a1_path=a.anchor, a2_path=a.anchor,
            episodes=a.episodes, seed=997000, b_behavior="focus",
            out_path=out_dir / "anchor-vs-focus-50.json",
        ),
        lambda: eval_3v3_single_learner(
            name="ctde20k_3v3_full20hp_1learner", port=8933, a1_path=a.a1,
            episodes=a.episodes, seed=999000,
            out_path=out_dir / "ctde20k-3v3-full20hp-50.json",
        ),
    ]

    summary = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs1 = [ex.submit(fn) for fn in wave1]
        for f in futs1:
            r = f.result()
            summary.append({k: v for k, v in r.items() if k != "rows"})
        futs2 = [ex.submit(fn) for fn in wave2]
        for f in futs2:
            r = f.result()
            summary.append({k: v for k, v in r.items() if k != "rows"})

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("ALL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
