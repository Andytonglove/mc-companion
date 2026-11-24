"""Evaluate independent A1/A2 policies against a frozen B1/B2 policy."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from mc_rl.entity_pointer import RecurrentEntityPointerPolicy
from mc_rl.nvn_league_env import NvnLeagueEnv

ID1 = torch.tensor([1.0, 0.0]); ID2 = torch.tensor([0.0, 1.0])


def load(path: str):
    model = RecurrentEntityPointerPolicy(hidden=128, heads=4, obs_v2=True,
                                         identity_size=2, a2_adapter=True).eval()
    ck = torch.load(path, map_location="cpu")
    model.load_state_dict(ck.get("state_dict", ck), strict=False)
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a1", required=True)
    p.add_argument("--a2", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--port", type=int, default=8930)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    A = [load(a.a1), load(a.a2)]
    B = load(a.b)
    env = NvnLeagueEnv(port=a.port)
    opts = {"sizes": {"A": 2, "B": 2},
            "controllers": {"A1": "learner", "A2": "learner", "B1": "learner", "B2": "learner"},
            "teamTermination": True, "cooperationReward": True, "randomSides": True}
    w = l = d = 0; rows = []
    for ep in range(a.episodes):
        obs, info = env.reset(seed=a.seed + ep, options=opts)
        hA = [m.zero_hidden(1) for m in A]; hB = [B.zero_hidden(1), B.zero_hidden(1)]
        for t in range(300):
            with torch.no_grad():
                bacts = []
                for s, ident in enumerate((ID1, ID2)):
                    ba, _, _, hb = B.act(obs[2+s], max_entities=7, hidden=hB[s], deterministic=True, identity=ident)
                    bacts.append(ba.numpy()); hB[s] = hb
                acts = []
                for s, ident in enumerate((ID1, ID2)):
                    aa, _, _, ha = A[s].act(obs[s], max_entities=7, hidden=hA[s], deterministic=True, identity=ident)
                    acts.append(aa.numpy()); hA[s] = ha
            obs, _, term, trunc, info_env = env.step([acts[0], acts[1], bacts[0], bacts[1]])
            if term or trunc:
                break
        if info_env.get("won"): w += 1
        elif info_env.get("lost"): l += 1
        else: d += 1
        rows.append({"episode": ep, "steps": t + 1, "won": bool(info_env.get("won")),
                     "lost": bool(info_env.get("lost")), "timeout": bool(info_env.get("timeout"))})
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"episodes": a.episodes, "wins": w, "losses": l, "draws": d,
                               "rows": rows}, indent=2))
    env.close()
    print(json.dumps({"episodes": a.episodes, "wins": w, "losses": l, "draws": d}))


if __name__ == "__main__":
    raise SystemExit(main())
