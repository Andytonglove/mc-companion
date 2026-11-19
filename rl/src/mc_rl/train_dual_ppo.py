"""Shared-policy PPO for 2v2 where A1 and A2 both act (dual learner)."""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import torch

from mc_rl.entity_pointer import RecurrentEntityPointerPolicy
from mc_rl.nvn_dual_env import NvnDualEnv
from mc_rl.train_entity_pointer_ppo import compute_gae


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8930)
    p.add_argument("--init", default="")
    p.add_argument("--steps", type=int, default=512)
    p.add_argument("--rollout", type=int, default=128)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--clip", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=90)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    model = RecurrentEntityPointerPolicy(hidden=128, heads=4, obs_v2=True)
    if a.init:
        ckpt = torch.load(a.init, map_location="cpu")
        model.load_state_dict(ckpt.get("state_dict", ckpt))
        print(f"loaded {a.init}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    env = NvnDualEnv(port=a.port, sizes={"A": 2, "B": 2})
    reset_options = {"sizes": {"A": 2, "B": 2}, "controllers": {"A1": "learner", "A2": "learner"}}
    obs, _ = env.reset(seed=a.seed, options=reset_options)
    hidden = [None, None]
    total = 0; update = 0
    while total < a.steps:
        obuf = [[], []]; abuf = []; logpbuf = []; rbuf = []; dbuf = []; vbuf = []
        for _ in range(a.rollout):
            acts = []; logps = []; vals = []
            for slot in (0, 1):
                act, logp, value, hid = model.act(obs[slot], max_entities=7, hidden=hidden[slot])
                acts.append(act); logps.append(float(logp)); vals.append(float(value))
                hidden[slot] = (hid[0].detach(), hid[1].detach())
                obuf[slot].append(obs[slot])
            nobs, reward, term, trunc, info = env.step([acts[0].numpy(), acts[1].numpy()])
            abuf.append(np.stack([acts[0].numpy(), acts[1].numpy()]))
            logpbuf.append(sum(logps)); rbuf.append(float(reward)); dbuf.append(bool(term or trunc)); vbuf.append(sum(vals) / 2.0)
            obs = nobs; total += 1
            if term or trunc:
                obs, _ = env.reset(seed=a.seed + total, options=reset_options)
                hidden = [None, None]
        with torch.no_grad():
            boots = []
            for slot in (0, 1):
                out = model.forward_obs(torch.as_tensor(obs[slot], dtype=torch.float32), max_entities=7, hidden=hidden[slot])
                boots.append(float(out.value.squeeze(-1)))
        adv, ret = compute_gae(np.asarray(rbuf), np.asarray(vbuf + [sum(boots) / 2.0]), np.asarray(dbuf))
        adv_t = torch.as_tensor(adv, dtype=torch.float32); ret_t = torch.as_tensor(ret, dtype=torch.float32)
        obs_t = [torch.as_tensor(np.asarray(obuf[s]), dtype=torch.float32) for s in (0, 1)]
        act_t = torch.as_tensor(np.asarray(abuf), dtype=torch.long)
        oldlogp_t = torch.as_tensor(np.asarray(logpbuf), dtype=torch.float32)
        n = len(rbuf)
        for _ in range(a.epochs):
            perm = torch.randperm(n)
            for start in range(0, n, 64):
                idx = perm[start:start+64]
                logps = []; ents = []; vals = []
                for slot in (0, 1):
                    out = model.forward_obs(obs_t[slot][idx], max_entities=7)
                    dists = [torch.distributions.Categorical(logits=out.target_logits)]
                    dists += [torch.distributions.Categorical(logits=l) for l in out.action_logits]
                    sl = torch.zeros(len(idx))
                    for h, d in zip(act_t[idx, slot].unbind(-1), dists):
                        sl = sl + d.log_prob(h)
                    logps.append(sl)
                    ents.append(sum(d.entropy() for d in dists))
                    vals.append(out.value.squeeze(-1))
                logp = logps[0] + logps[1]
                ratio = torch.exp(logp - oldlogp_t[idx])
                pg = -torch.min(ratio * adv_t[idx], torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * adv_t[idx]).mean()
                vloss = 0.5 * (((vals[0] + vals[1]) / 2.0) - ret_t[idx]).pow(2).mean()
                ent = (ents[0] + ents[1]).mean()
                loss = pg + 0.5 * vloss - 0.01 * ent
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5); opt.step()
        update += 1
        print(f"update {update} total {total} reward_sum {float(np.sum(rbuf)):.2f}", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "hidden": 128, "obs_v2": True}, out / "policy.pt")
    # fixed 2v2 eval with the same dual policy
    wins = 0
    for i in range(a.eval_episodes):
        obs, _ = env.reset(seed=960000 + i, options=reset_options)
        done = False; hidden = [None, None]; steps = 0
        while not done and steps < 240:
            acts = []
            for slot in (0, 1):
                act, _, _, hid = model.act(obs[slot], max_entities=7, hidden=hidden[slot], deterministic=True)
                acts.append(act.numpy()); hidden[slot] = hid
            obs, _, term, trunc, info = env.step(acts); done = term or trunc; steps += 1
        wins += int(bool(info.get("won")))
    (out / "eval.json").write_text(__import__("json").dumps({"episodes": a.eval_episodes, "wins": wins}, indent=2))
    print(f"EVAL {{\"episodes\": {a.eval_episodes}, \"wins\": {wins}}}")
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
