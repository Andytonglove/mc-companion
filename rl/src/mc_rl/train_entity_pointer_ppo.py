"""Minimal PPO for the entity-attention + pointer policy (2v2 334 env).

This is a first integration smoke, not a general NvN trainer: it uses the
existing NbotTargetEnv (4 slots) and a simple non-recurrent PPO loop.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mc_rl.entity_pointer import EntityPointerPolicy, RecurrentEntityPointerPolicy
from mc_rl.opponent_pool import PFSPPool
from mc_rl.nbot_target_env import NbotTargetEnv
from mc_rl.nvn_target_env import NvnTargetEnv


def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    adv = np.zeros_like(rewards, dtype=np.float32)
    last = 0.0
    for t in reversed(range(len(rewards))):
        next_value = 0.0 if dones[t] else (values[t + 1] if t + 1 < len(values) else 0.0)
        nonterminal = 0.0 if dones[t] else 1.0
        delta = rewards[t] + gamma * next_value - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv, adv + np.asarray(values[:len(adv)], dtype=np.float32)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8920)
    p.add_argument("--init", default="")
    p.add_argument("--steps", type=int, default=512)
    p.add_argument("--rollout", type=int, default=128)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--clip", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=90)
    p.add_argument("--out", required=True)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--eval-seed", type=int, default=200000)
    p.add_argument("--nvn", action="store_true")
    p.add_argument("--a-size", type=int, default=2)
    p.add_argument("--b-size", type=int, default=3)
    p.add_argument("--max-entities", type=int, default=4)
    p.add_argument("--b-hp", type=int, default=20)
    p.add_argument("--recurrent", action="store_true")
    p.add_argument("--b-behavior", default="standard")
    p.add_argument("--b-gear", default="default")
    p.add_argument("--distance", type=float, default=3.5)
    p.add_argument("--opponent-pool", action="store_true")
    p.add_argument("--obs-v2", action="store_true")
    p.add_argument("--pfsp-alpha", type=float, default=1.0)
    p.add_argument("--pfsp-floor", type=float, default=0.0)
    p.add_argument("--standard-warmup-steps", type=int, default=0)
    a = p.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    sizes = {"A": a.a_size, "B": a.b_size}
    env = NvnTargetEnv(port=a.port, sizes=sizes, obs_v2=a.obs_v2) if a.nvn else NbotTargetEnv(port=a.port)
    reset_kwargs = {"options": {"sizes": sizes, "bBehavior": a.b_behavior, "bGear": a.b_gear, "distance": a.distance}} if a.nvn else {}
    if a.nvn and a.b_hp < 20:
        reset_kwargs["options"]["healths"] = {f"B{i}": a.b_hp for i in range(1, a.b_size + 1)}
    model = (RecurrentEntityPointerPolicy if a.recurrent else EntityPointerPolicy)(hidden=128, heads=4, obs_v2=a.obs_v2)
    if a.init:
        ckpt = torch.load(a.init, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"] if "state_dict" in ckpt else ckpt)
        print(f"loaded {a.init}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    pool = PFSPPool(alpha=a.pfsp_alpha, floor=a.pfsp_floor) if (a.nvn and a.opponent_pool) else None
    pool_rng = np.random.default_rng(a.seed + 12345)
    current_profile = None
    def reset_training(seed: int):
        nonlocal current_profile
        if pool is not None and total >= a.standard_warmup_steps:
            current_profile = pool.sample(pool_rng)
            return env.reset(seed=seed, options=current_profile.options())
        current_profile = None
        return env.reset(seed=seed, **reset_kwargs)
    total = 0; update = 0
    while total < a.steps:
        obs_buf=[]; act_buf=[]; logp_buf=[]; rew_buf=[]; done_buf=[]; val_buf=[]; hid_buf=[]
        hidden = None
        obs, _ = reset_training(a.seed + update)
        for _ in range(a.rollout):
            obs_t = torch.as_tensor(obs, dtype=torch.float32)
            if a.recurrent:
                action, logp, value, hidden = model.act(obs_t, max_entities=a.max_entities, hidden=hidden)
            else:
                action, logp, value = model.act(obs_t, max_entities=a.max_entities)
            nobs, reward, term, trunc, info = env.step(action.numpy())
            obs_buf.append(obs); act_buf.append(action.numpy()); logp_buf.append(float(logp)); rew_buf.append(float(reward)); done_buf.append(bool(term or trunc)); val_buf.append(float(value))
            if a.recurrent:
                hid_buf.append((hidden[0].detach(), hidden[1].detach()))
            total += 1
            obs = nobs
            if term or trunc:
                if pool is not None and current_profile is not None:
                    pool.update(current_profile, bool(info.get("won")))
                obs, _ = reset_training(a.seed + update + total)
                hidden = None
        # bootstrap value of the last obs
        with torch.no_grad():
            last = model.forward_obs(torch.as_tensor(obs, dtype=torch.float32), max_entities=a.max_entities, hidden=hidden) if a.recurrent else model.forward_obs(torch.as_tensor(obs, dtype=torch.float32), max_entities=a.max_entities)
            last_value = float(last.value.squeeze(-1))
        adv, ret = compute_gae(np.asarray(rew_buf), np.asarray(val_buf + [last_value]), np.asarray(done_buf))
        adv_t = torch.as_tensor(adv, dtype=torch.float32); ret_t = torch.as_tensor(ret, dtype=torch.float32)
        obs_t = torch.as_tensor(np.asarray(obs_buf), dtype=torch.float32)
        act_t = torch.as_tensor(np.asarray(act_buf), dtype=torch.long)
        oldlogp_t = torch.as_tensor(np.asarray(logp_buf), dtype=torch.float32)
        n = len(obs_buf)
        for _ in range(a.epochs):
            perm = torch.randperm(n)
            for start in range(0, n, 64):
                idx = perm[start:start+64]
                if a.recurrent:
                    hb = (torch.stack([hid_buf[i][0][0] for i in idx]),
                          torch.stack([hid_buf[i][1][0] for i in idx]))
                    logp, entropy, value, _ = model.evaluate_obs_actions(obs_t[idx], act_t[idx], max_entities=a.max_entities, hidden=hb)
                else:
                    logp, entropy, value = model.evaluate_obs_actions(obs_t[idx], act_t[idx], max_entities=a.max_entities)
                ratio = torch.exp(logp - oldlogp_t[idx])
                pg = -torch.min(ratio * adv_t[idx], torch.clamp(ratio, 1-a.clip, 1+a.clip) * adv_t[idx]).mean()
                vf = nn.functional.mse_loss(value, ret_t[idx])
                loss = pg + 0.5 * vf - 0.01 * entropy.mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 0.5); opt.step()
        update += 1
        print(f"update {update} total {total} reward_sum {sum(rew_buf):.2f}", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "hidden": 128}, out / "policy.pt")
    if pool is not None:
        pool.save(str(out / "opponent_pool.json"))
    # deterministic eval
    wins = 0; rows = []
    for i in range(a.eval_episodes):
        obs, info = env.reset(seed=a.eval_seed + i, **reset_kwargs); done=False; steps=0; hidden=None
        while not done and steps < 240:
            if a.recurrent:
                action, _, _, hidden = model.act(torch.as_tensor(obs, dtype=torch.float32), max_entities=a.max_entities, deterministic=True, hidden=hidden)
            else:
                action, _, _ = model.act(torch.as_tensor(obs, dtype=torch.float32), max_entities=a.max_entities, deterministic=True)
            obs, _, term, trunc, info = env.step(action.numpy()); done=term or trunc; steps += 1
        win = bool(info.get("won")); wins += int(win); rows.append({"win": win, "steps": steps, "teamHP": info.get("teamHP")})
    env.close()
    result = {"episodes": a.eval_episodes, "wins": wins, "rows": rows}
    (out / "eval.json").write_text(json.dumps(result, indent=2))
    print("EVAL", json.dumps({"episodes": a.eval_episodes, "wins": wins}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
