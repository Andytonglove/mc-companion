"""CTDE with independent A1/A2 actors, per-agent critics and difference rewards.

A1 reward = its attributed damage contribution + half terminal.
A2 reward = team reward - A1 reward (difference/residual).
Both actors execute on local obs; critics see o1+o2+team stats.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
from mc_rl.entity_pointer import RecurrentEntityPointerPolicy
from mc_rl.mappo import CentralizedCritic, team_stats_from_info
from mc_rl.nvn_league_env import NvnLeagueEnv
from mc_rl.train_entity_pointer_ppo import compute_gae

ID1 = torch.tensor([1.0, 0.0]); ID2 = torch.tensor([0.0, 1.0])


def make_actor(init: str):
    m = RecurrentEntityPointerPolicy(hidden=128, heads=4, obs_v2=True, identity_size=2, a2_adapter=True)
    ck = torch.load(init, map_location="cpu")
    m.load_state_dict(ck.get("state_dict", ck), strict=False)
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True)
    p.add_argument("--steps", type=int, default=2048)
    p.add_argument("--rollout", type=int, default=256)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--bc-coef", type=float, default=0.05)
    p.add_argument("--kl-coef", type=float, default=0.1)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=94)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    actors = [make_actor(a.init), make_actor(a.init)]
    refs = [make_actor(a.init), make_actor(a.init)]
    for r in refs:
        for q in r.parameters():
            q.requires_grad_(False)
    opp = make_actor(a.init)
    critics = [CentralizedCritic(717, 256), CentralizedCritic(717, 256)]
    opts_actor = [torch.optim.Adam(m.parameters(), lr=a.lr) for m in actors]
    opts_critic = [torch.optim.Adam(c.parameters(), lr=a.lr) for c in critics]
    env = NvnLeagueEnv(port=8930)
    opts = {"sizes": {"A": 2, "B": 2},
            "controllers": {"A1": "learner", "A2": "learner", "B1": "learner", "B2": "learner"},
            "teamTermination": True, "cooperationReward": True, "randomSides": True}
    obs, info = env.reset(seed=a.seed, options=opts)
    hA = [m.zero_hidden(1) for m in actors]
    hB = [opp.zero_hidden(1), opp.zero_hidden(1)]
    total = 0; update = 0
    while total < a.steps:
        obuf = [[], []]; abuf = [[], []]; lpbuf = [[], []]
        hbuf = [[], []]; cbuf = [[], []]; tbuf = [[], []]
        r1buf = []; r2buf = []; dbuf = []; v1buf = []; v2buf = []; tsbuf = []
        for _ in range(a.rollout):
            acts = []; logps = []
            with torch.no_grad():
                bacts = []
                for slot, ident in enumerate((ID1, ID2)):
                    ba, _, _, hb = opp.act(obs[2+slot], max_entities=7, hidden=hB[slot], identity=ident)
                    bacts.append(ba.numpy()); hB[slot] = (hb[0], hb[1])
            for slot, ident in enumerate((ID1, ID2)):
                hi, ci = hA[slot]
                hbuf[slot].append(hi.reshape(128).clone()); cbuf[slot].append(ci.reshape(128).clone())
                act, lp, _, hid = actors[slot].act(obs[slot], max_entities=7, hidden=hA[slot], identity=ident)
                acts.append(act.numpy()); logps.append(float(lp)); hA[slot] = (hid[0], hid[1])
                obuf[slot].append(obs[slot]); abuf[slot].append(act.numpy()); lpbuf[slot].append(logps[-1])
                t = info.get("teacherActionA2" if slot == 1 else "teacherAction")
                tbuf[slot].append(np.asarray(t if t is not None else [0] * 8, dtype=np.int64))
            ts = team_stats_from_info(info)
            with torch.no_grad():
                o1 = torch.as_tensor(obs[0], dtype=torch.float32).unsqueeze(0)
                o2 = torch.as_tensor(obs[1], dtype=torch.float32).unsqueeze(0)
                tst = torch.as_tensor(ts, dtype=torch.float32).unsqueeze(0)
                v1 = float(critics[0](o1, o2, tst).squeeze())
                v2 = float(critics[1](o1, o2, tst).squeeze())
            nobs, team_r, term, trunc, info = env.step([acts[0], acts[1], bacts[0], bacts[1]])
            dealt = info.get("dealtByBot", {}) or {}
            taken = info.get("damageByBot", {}) or {}
            terminal = 10.0 if info.get("won") else (-5.0 if info.get("lost") else 0.0)
            # A1 gets its own attributed contribution; A2 gets the residual
            # team reward (difference-style decomposition).
            r1 = float(dealt.get("A1", 0.0)) - 0.6 * float(taken.get("A1", 0.0)) + 0.5 * terminal
            r2 = float(team_r) - r1
            r1buf.append(r1); r2buf.append(r2); dbuf.append(bool(term or trunc))
            v1buf.append(v1); v2buf.append(v2); tsbuf.append(ts); obs = nobs; total += 1
            if term or trunc:
                obs, info = env.reset(seed=a.seed + total, options=opts)
                hA = [m.zero_hidden(1) for m in actors]
                hB = [opp.zero_hidden(1), opp.zero_hidden(1)]
        with torch.no_grad():
            ts = torch.as_tensor(team_stats_from_info(info), dtype=torch.float32).unsqueeze(0)
            o1 = torch.as_tensor(obs[0], dtype=torch.float32).unsqueeze(0)
            o2 = torch.as_tensor(obs[1], dtype=torch.float32).unsqueeze(0)
            b1 = float(critics[0](o1, o2, ts).squeeze()); b2 = float(critics[1](o1, o2, ts).squeeze())
        adv1, ret1 = compute_gae(np.asarray(r1buf), np.asarray(v1buf + [b1]), np.asarray(dbuf))
        adv2, ret2 = compute_gae(np.asarray(r2buf), np.asarray(v2buf + [b2]), np.asarray(dbuf))
        adv = [(adv1 - adv1.mean()) / (adv1.std() + 1e-8), (adv2 - adv2.mean()) / (adv2.std() + 1e-8)]
        rets = [ret1, ret2]
        o = [torch.as_tensor(np.asarray(obuf[s]), dtype=torch.float32) for s in (0, 1)]
        ac = [torch.as_tensor(np.asarray(abuf[s]), dtype=torch.long) for s in (0, 1)]
        lp = [torch.as_tensor(np.asarray(lpbuf[s]), dtype=torch.float32) for s in (0, 1)]
        h = [torch.as_tensor(np.stack(hbuf[s]), dtype=torch.float32) for s in (0, 1)]
        c = [torch.as_tensor(np.stack(cbuf[s]), dtype=torch.float32) for s in (0, 1)]
        tt = [torch.as_tensor(np.asarray(tbuf[s]), dtype=torch.long) for s in (0, 1)]
        ts_t = torch.as_tensor(np.asarray(tsbuf), dtype=torch.float32)
        advt = [torch.as_tensor(x, dtype=torch.float32) for x in adv]
        rett = [torch.as_tensor(x, dtype=torch.float32) for x in rets]
        n = len(dbuf)
        for _ in range(a.epochs):
            perm = torch.randperm(n)
            for start in range(0, n, 64):
                idx = perm[start:start+64]
                for slot in (0, 1):
                    out = actors[slot].forward_obs(o[slot][idx], max_entities=7,
                                                   hidden=(h[slot][idx], c[slot][idx]),
                                                   identity=(ID1 if slot == 0 else ID2))
                    dists = [torch.distributions.Categorical(logits=out.target_logits)] + \
                            [torch.distributions.Categorical(logits=x) for x in out.action_logits]
                    logp = torch.zeros(len(idx))
                    for k, d in zip(ac[slot][idx].unbind(-1), dists):
                        logp = logp + d.log_prob(k)
                    ratio = torch.exp(logp - lp[slot][idx])
                    surr = torch.min(ratio * advt[slot][idx], torch.clamp(ratio, .8, 1.2) * advt[slot][idx])
                    loss = -surr.mean()
                    if slot == 1 and a.bc_coef > 0:
                        tgt = tt[slot][idx]
                        bc = torch.nn.functional.cross_entropy(out.target_logits, tgt[:, 0])
                        for j, head in enumerate(out.action_logits):
                            bc = bc + torch.nn.functional.cross_entropy(head, tgt[:, j+1])
                        loss = loss + a.bc_coef * bc
                    if a.kl_coef > 0:
                        with torch.no_grad():
                            ref = refs[slot].forward_obs(o[slot][idx], max_entities=7,
                                                         hidden=(h[slot][idx], c[slot][idx]),
                                                         identity=(ID1 if slot == 0 else ID2))
                        kl = torch.distributions.kl_divergence(
                            torch.distributions.Categorical(logits=ref.target_logits),
                            torch.distributions.Categorical(logits=out.target_logits)).mean()
                        for rl, cl in zip(ref.action_logits, out.action_logits):
                            kl = kl + torch.distributions.kl_divergence(
                                torch.distributions.Categorical(logits=rl),
                                torch.distributions.Categorical(logits=cl)).mean()
                        loss = loss + a.kl_coef * kl
                    vp = critics[slot](o[0][idx], o[1][idx], ts_t[idx]).squeeze(-1)
                    loss = loss + 0.5 * (vp - rett[slot][idx]).pow(2).mean()
                    opts_actor[slot].zero_grad(); opts_critic[slot].zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(actors[slot].parameters(), 0.5)
                    torch.nn.utils.clip_grad_norm_(critics[slot].parameters(), 0.5)
                    opts_actor[slot].step(); opts_critic[slot].step()
        update += 1
        print(f"update {update} total {total} r1 {sum(r1buf):.1f} r2 {sum(r2buf):.1f}", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for slot in (0, 1):
        torch.save({"state_dict": actors[slot].state_dict(), "hidden": 128, "obs_v2": True,
                    "identity_size": 2, "a2_adapter": True}, out / f"a{slot+1}.pt")
    wins = losses = draws = 0
    for i in range(a.eval_episodes):
        obs, info = env.reset(seed=990000 + i, options=opts)
        hA = [m.zero_hidden(1) for m in actors]; hB = [opp.zero_hidden(1), opp.zero_hidden(1)]
        steps = 0
        while True:
            with torch.no_grad():
                bacts = []
                for slot, ident in enumerate((ID1, ID2)):
                    ba, _, _, hb = opp.act(obs[2+slot], max_entities=7, hidden=hB[slot], deterministic=True, identity=ident)
                    bacts.append(ba.numpy()); hB[slot] = (hb[0], hb[1])
                acts = []
                for slot, ident in enumerate((ID1, ID2)):
                    aa, _, _, ha = actors[slot].act(obs[slot], max_entities=7, hidden=hA[slot], deterministic=True, identity=ident)
                    acts.append(aa.numpy()); hA[slot] = (ha[0], ha[1])
            obs, _, term, trunc, info = env.step([acts[0], acts[1], bacts[0], bacts[1]])
            steps += 1
            if term or trunc or steps >= 300:
                break
        if info.get("won"): wins += 1
        elif info.get("lost"): losses += 1
        else: draws += 1
    (out / "eval.json").write_text(json.dumps({"episodes": a.eval_episodes, "wins": wins,
                                                 "losses": losses, "draws": draws}, indent=2))
    print("EVAL", json.dumps({"wins": wins, "losses": losses, "draws": draws}))
    env.close(); return 0


if __name__ == "__main__":
    raise SystemExit(main())
