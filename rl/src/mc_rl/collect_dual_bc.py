"""Collect scripted A1/A2 teacher demos for dual-learner BC."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from mc_rl.nvn_dual_env import NvnDualEnv


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8930)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=980000)
    p.add_argument("--max-steps", type=int, default=240)
    p.add_argument("--random-sides", action="store_true")
    p.add_argument("--ego-centric", action="store_true")
    p.add_argument("--a-gear", default="default")
    p.add_argument("--b-gear", default="default")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    sizes = {"A": 2, "B": 2}
    env = NvnDualEnv(port=a.port, sizes=sizes, ego_centric=bool(a.ego_centric))
    o1 = []; o2 = []; a1 = []; a2 = []; eps = []
    zero = np.zeros(8, dtype=np.int64)
    try:
        for ep in range(a.episodes):
            opts = {"sizes": sizes, "controllers": {"A1": "scripted", "A2": "scripted"},
                    "cooperationReward": False, "includeA2Obs": True,
                    "randomSides": bool(a.random_sides),
                    "aGear": a.a_gear, "bGear": a.b_gear}
            obs, info = env.reset(seed=a.seed + ep, options=opts)
            teacher = [info.get("teacherAction"), info.get("teacherActionA2")]
            done = False; steps = 0
            while not done and steps < a.max_steps:
                o1.append(obs[0]); o2.append(obs[1])
                a1.append(np.asarray(teacher[0] if teacher[0] is not None else zero, dtype=np.int64))
                a2.append(np.asarray(teacher[1] if teacher[1] is not None else zero, dtype=np.int64))
                eps.append(ep)
                obs, _, term, trunc, info = env.step([zero, zero])
                teacher = [info.get("teacherAction"), info.get("teacherActionA2")]
                done = term or trunc; steps += 1
    finally:
        env.close()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, obs1=np.asarray(o1, dtype=np.float32), obs2=np.asarray(o2, dtype=np.float32),
                        act1=np.asarray(a1, dtype=np.int64), act2=np.asarray(a2, dtype=np.int64),
                        episodeIds=np.asarray(eps, dtype=np.int64))
    print(json.dumps({"episodes": a.episodes, "samples": len(o1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
