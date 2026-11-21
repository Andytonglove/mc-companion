"""Evaluate a 717-d NvN policy against a single mob via the multi-mob bridge."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from mc_rl.entity_pointer import RecurrentEntityPointerPolicy
from mc_rl.nvn_mob_env import NvnMobEnv


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--port", type=int, default=8910)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=1100000)
    p.add_argument("--target-type", default="zombie")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    ckpt = torch.load(a.checkpoint, map_location="cpu")
    model = RecurrentEntityPointerPolicy(
        hidden=int(ckpt.get("hidden", 128)), heads=4, obs_v2=True,
        identity_size=int(ckpt.get("identity_size", 0)),
        a2_adapter=bool(ckpt.get("a2_adapter", False)),
    )
    model.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)
    model.eval()
    env = NvnMobEnv(port=a.port)
    ident = torch.tensor([1.0, 0.0])
    wins = 0; rows = []
    try:
        for i in range(a.episodes):
            obs, info = env.reset(seed=a.seed + i, options={"types": [a.target_type], "maxSteps": 200})
            done = False; steps = 0; hidden = None
            while not done and steps < 220:
                act, _, _, hidden = model.act(obs, max_entities=7, hidden=hidden,
                                               deterministic=True, identity=ident)
                obs, _, term, trunc, info = env.step(act.numpy())
                done = term or trunc; steps += 1
            win = bool(info.get("alive", 1) == 0 and float(info.get("selfHealth", 0) or 0) > 0)
            wins += int(win); rows.append({"win": win, "steps": steps, "info": info})
    finally:
        env.client.close()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"checkpoint": a.checkpoint, "episodes": a.episodes, "wins": wins,
                               "target_type": a.target_type, "rows": rows}, indent=2))
    print(json.dumps({"episodes": a.episodes, "wins": wins, "target_type": a.target_type}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
