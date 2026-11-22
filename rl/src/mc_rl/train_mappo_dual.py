"""MAPPO-style shared actor + centralized critic for 2v2 NvN."""
from __future__ import annotations
import argparse, json
from pathlib import Path

import numpy as np
import torch

from mc_rl.entity_pointer import RecurrentEntityPointerPolicy
from mc_rl.mappo import CentralizedCritic, team_stats_from_info
from mc_rl.nvn_dual_env import NvnDualEnv
from mc_rl.train_entity_pointer_ppo import compute_gae

ID1 = torch.tensor([1.0, 0.0], dtype=torch.float32)
ID2 = torch.tensor([0.0, 1.0], dtype=torch.float32)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8930)
    p.add_argument("--init", default="")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--rollout", type=int, default=256)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=92)
    p.add_argument("--bc-coef", type=float, default=0.0)
    p.add_argument("--bc-agent", choices=["a2", "both"], default="a2")
    p.add_argument("--a2-adapter", action="store_true")
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    actor = RecurrentEntityPointerPolicy(hidden=128, heads=4, obs_v2=True, identity_size=2,
                                         a2_adapter=a.a2_adapter)
    if a.init:
        ckpt = torch.load(a.init, map_location="cpu")
        state = ckpt.get("state_dict", ckpt)
        # identity_proj is new; keep the old actor weights for all shared layers.
        actor.load_state_dict(state, strict=False)
        print(f"loaded {a.init}", flush=True)
    critic = CentralizedCritic(obs_dim=717, hidden=256)
    opt_actor = torch.optim.Adam(actor.parameters(), lr=a.lr)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=a.lr)
    env = NvnDualEnv(port=a.port, sizes={"A": 2, "B": 2})
    reset_options = {"sizes": {"A": 2, "B": 2}, "controllers": {"A1": "learner", "A2": "learner"}}
    obs, info = env.reset(seed=a.seed, options=reset_options)
    hidden = [actor.zero_hidden(1), actor.zero_hidden(1)]
    teacher = [info.get("teacherAction"), info.get("teacherActionA2")]
    total = 0; update = 0
    while total < a.steps:
        obuf = [[], []]; abuf = [[], []]; logpbuf = [[], []]
        hbuf = [[], []]; cbuf = [[], []]
        rbuf = []; dbuf = []; vbuf = []; alivebuf = [] ; tsbuf = []
        tbuf = [[], []]
        for _ in range(a.rollout):
            acts = []; logps = []
            for slot, ident in enumerate((ID1, ID2)):
                ta = teacher[slot]
                tbuf[slot].append(np.asarray(ta if ta is not None else [0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64))
                h_in, c_in = hidden[slot]
                hbuf[slot].append(h_in.detach().clone().reshape(128))
                cbuf[slot].append(c_in.detach().clone().reshape(128))
                act, logp, _, hid = actor.act(obs[slot], max_entities=7, hidden=hidden[slot], identity=ident)
                acts.append(act); logps.append(float(logp))
                hidden[slot] = (hid[0].detach(), hid[1].detach())
                obuf[slot].append(obs[slot])
                abuf[slot].append(act.numpy()); logpbuf[slot].append(logps[-1])
            ts = team_stats_from_info(info)
            with torch.no_grad():
                v = float(critic(
                    torch.as_tensor(obs[0], dtype=torch.float32).unsqueeze(0),
                    torch.as_tensor(obs[1], dtype=torch.float32).unsqueeze(0),
                    torch.as_tensor(ts, dtype=torch.float32).unsqueeze(0),
                ).squeeze())
            dead = info.get("dead", {}) or {}
            alive = [0.0 if dead.get("A1") else 1.0, 0.0 if dead.get("A2") else 1.0]
            nobs, reward, term, trunc, info = env.step(acts)
            rbuf.append(float(reward)); dbuf.append(bool(term or trunc)); vbuf.append(v)
            alivebuf.append(alive); tsbuf.append(ts)
            obs = nobs; total += 1
            teacher = [info.get("teacherAction"), info.get("teacherActionA2")]
            if term or trunc:
                obs, info = env.reset(seed=a.seed + total, options=reset_options)
                teacher = [info.get("teacherAction"), info.get("teacherActionA2")]
                hidden = [actor.zero_hidden(1), actor.zero_hidden(1)]
        with torch.no_grad():
            ts = torch.as_tensor(team_stats_from_info(info), dtype=torch.float32).unsqueeze(0)
            boot = float(critic(
                torch.as_tensor(obs[0], dtype=torch.float32).unsqueeze(0),
                torch.as_tensor(obs[1], dtype=torch.float32).unsqueeze(0), ts).squeeze())
        adv, ret = compute_gae(np.asarray(rbuf), np.asarray(vbuf + [boot]), np.asarray(dbuf))
        adv_t = torch.as_tensor(adv, dtype=torch.float32)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        ret_t = torch.as_tensor(ret, dtype=torch.float32)
        o_t = [torch.as_tensor(np.asarray(obuf[s]), dtype=torch.float32) for s in (0, 1)]
        a_t = [torch.as_tensor(np.asarray(abuf[s]), dtype=torch.long) for s in (0, 1)]
        oldlogp_t = [torch.as_tensor(np.asarray(logpbuf[s]), dtype=torch.float32) for s in (0, 1)]
        alive_t = torch.as_tensor(np.asarray(alivebuf), dtype=torch.float32)
        t_t = [torch.as_tensor(np.asarray(tbuf[s]), dtype=torch.long) for s in (0, 1)]
        h_t = [torch.as_tensor(np.asarray(np.stack(hbuf[s]), dtype=np.float32)) for s in (0, 1)]
        c_t = [torch.as_tensor(np.asarray(np.stack(cbuf[s]), dtype=np.float32)) for s in (0, 1)]
        ts_t = torch.as_tensor(np.asarray(tsbuf), dtype=torch.float32)
        n = len(rbuf)
        for _ in range(a.epochs):
            perm = torch.randperm(n)
            for start in range(0, n, 64):
                idx = perm[start:start+64]
                actor_losses = []
                entropies = []
                for slot, ident in enumerate((ID1, ID2)):
                    out = actor.forward_obs(o_t[slot][idx], max_entities=7,
                                            hidden=(h_t[slot][idx], c_t[slot][idx]), identity=ident)
                    dists = [torch.distributions.Categorical(logits=out.target_logits)]
                    dists += [torch.distributions.Categorical(logits=l) for l in out.action_logits]
                    logp = torch.zeros(len(idx))
                    for h, d in zip(a_t[slot][idx].unbind(-1), dists):
                        logp = logp + d.log_prob(h)
                    ratio = torch.exp(logp - oldlogp_t[slot][idx])
                    surr = torch.min(ratio * adv_t[idx], torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * adv_t[idx])
                    mask = alive_t[idx, slot]
                    actor_losses.append(-(surr * mask).sum() / mask.sum().clamp_min(1.0))
                    if a.bc_coef > 0 and (a.bc_agent == "both" or slot == 1):
                        target = t_t[slot][idx]
                        bc = torch.nn.functional.cross_entropy(out.target_logits, target[:, 0])
                        for j, head in enumerate(out.action_logits):
                            bc = bc + torch.nn.functional.cross_entropy(head, target[:, j + 1])
                        actor_losses[-1] = actor_losses[-1] + a.bc_coef * bc
                    entropies.append(sum(d.entropy() for d in dists).mean())
                actor_loss = sum(actor_losses) / 2.0 - 0.01 * (sum(entropies) / 2.0)
                v_pred = critic(o_t[0][idx], o_t[1][idx], ts_t[idx]).squeeze(-1)
                critic_loss = 0.5 * (v_pred - ret_t[idx]).pow(2).mean()
                opt_actor.zero_grad(); opt_critic.zero_grad()
                (actor_loss + 0.5 * critic_loss).backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                opt_actor.step(); opt_critic.step()
        update += 1
        print(f"update {update} total {total} reward_sum {float(np.sum(rbuf)):.2f}", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": actor.state_dict(), "hidden": 128, "obs_v2": True,
                "identity_size": 2, "a2_adapter": a.a2_adapter}, out / "policy.pt")
    torch.save({"state_dict": critic.state_dict()}, out / "critic.pt")
    wins = 0
    for i in range(a.eval_episodes):
        obs, info = env.reset(seed=970000 + i, options=reset_options)
        done = False; hidden = [actor.zero_hidden(1), actor.zero_hidden(1)]; steps = 0
        while not done and steps < 300:
            acts = []
            for slot, ident in enumerate((ID1, ID2)):
                act, _, _, hid = actor.act(obs[slot], max_entities=7, hidden=hidden[slot],
                                           deterministic=True, identity=ident)
                acts.append(act.numpy()); hidden[slot] = hid
            obs, _, term, trunc, info = env.step(acts); done = term or trunc; steps += 1
        wins += int(bool(info.get("won")))
    (out / "eval.json").write_text(json.dumps({"episodes": a.eval_episodes, "wins": wins}, indent=2))
    print(f"EVAL {json.dumps({'episodes': a.eval_episodes, 'wins': wins})}")
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
