"""Evaluate the same policy on both A1 and A2 in 2v2."""
from __future__ import annotations
import argparse, json
from pathlib import Path

import numpy as np
import torch

from mc_rl.entity_pointer import RecurrentEntityPointerPolicy
from mc_rl.nvn_dual_env import NvnDualEnv


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--port", type=int, default=8930)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=950000)
    p.add_argument("--b-behavior", default="standard")
    p.add_argument("--a-gear", default="default")
    p.add_argument("--b-gear", default="default")
    p.add_argument("--distance", type=float, default=3.5)
    p.add_argument("--random-sides", action="store_true")
    p.add_argument("--ego-centric", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    ckpt = torch.load(a.checkpoint, map_location="cpu")
    ego_centric = bool(a.ego_centric or ckpt.get("ego_centric", False))
    model = RecurrentEntityPointerPolicy(hidden=int(ckpt.get("hidden", 128)), heads=4, obs_v2=True,
                                         identity_size=int(ckpt.get("identity_size", 0)),
                                         a2_adapter=bool(ckpt.get("a2_adapter", False)))
    model.load_state_dict(ckpt.get("state_dict", ckpt))
    model.eval()
    sizes = {"A": 2, "B": 2}
    env = NvnDualEnv(port=a.port, sizes=sizes, ego_centric=ego_centric)
    wins = 0; rows = []
    try:
        for i in range(a.episodes):
            obs, _ = env.reset(seed=a.seed + i, options={
                "sizes": sizes, "controllers": {"A1": "learner", "A2": "learner"},
                "bBehavior": a.b_behavior, "aGear": a.a_gear, "bGear": a.b_gear,
                "distance": a.distance, "randomSides": bool(a.random_sides),
            })
            done = False; steps = 0; hidden1 = hidden2 = None
            while not done and steps < 240:
                actions = []
                for slot, hid in enumerate((hidden1, hidden2)):
                    ident = torch.tensor([1.0, 0.0] if slot == 0 else [0.0, 1.0])
                    act, _, _, hid = model.act(obs[slot], max_entities=7, hidden=hid, deterministic=True, identity=ident)
                    actions.append(act.numpy())
                    if slot == 0: hidden1 = hid
                    else: hidden2 = hid
                obs, _, term, trunc, info = env.step(actions)
                done = term or trunc; steps += 1
            wins += int(bool(info.get("won")))
            rows.append({"win": bool(info.get("won")), "steps": steps})
    finally:
        env.close()
    result = {"checkpoint": a.checkpoint, "episodes": a.episodes, "wins": wins, "rows": rows}
    Path(a.out).write_text(json.dumps(result, indent=2))
    print(json.dumps({"episodes": a.episodes, "wins": wins}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
