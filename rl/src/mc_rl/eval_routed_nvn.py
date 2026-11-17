"""Evaluate the config-conditioned flat/pointer mixture."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from mc_rl.nvn_target_env import NvnTargetEnv
from mc_rl.routed_nvn import RoutedAgent


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--flat", required=True)
    p.add_argument("--pointer", required=True)
    p.add_argument("--port", type=int, default=8930)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=850000)
    p.add_argument("--config", default="1v1,1v2,2v2")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    agent = RoutedAgent(a.flat, a.pointer)
    configs = []
    for c in a.config.split(","):
        left, right = c.split("v")
        configs.append((int(left), int(right)))
    rows = []
    for ai, bi in configs:
        sizes = {"A": ai, "B": bi}
        env = NvnTargetEnv(port=a.port, sizes=sizes)
        wins = 0
        try:
            for i in range(a.episodes):
                opts = {"sizes": sizes}
                if bi >= 2:
                    opts["healths"] = {f"B{j}": 12 for j in range(1, bi + 1)}
                obs, _ = env.reset(seed=a.seed + i, options=opts)
                agent.reset(); done = False; steps = 0; kinds = []
                while not done and steps < 240:
                    act, kind = agent.act(obs, sizes); kinds.append(kind)
                    obs, _, term, trunc, info = env.step(act.numpy()); done = term or trunc; steps += 1
                wins += int(bool(info.get("won")))
                rows.append({"A": ai, "B": bi, "win": bool(info.get("won")), "steps": steps, "route": kinds[0] if kinds else None})
        finally:
            env.close()
        print(json.dumps({"A": ai, "B": bi, "wins": wins, "episodes": a.episodes}), flush=True)
    out = {"flat": a.flat, "pointer": a.pointer, "episodes": a.episodes, "rows": rows,
           "summary": {f"{ai}v{bi}": sum(1 for r in rows if r["A"] == ai and r["B"] == bi and r["win"]) for ai, bi in configs}}
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out["summary"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
