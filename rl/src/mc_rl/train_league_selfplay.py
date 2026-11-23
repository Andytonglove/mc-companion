"""One-sided league self-play: A1/A2 learn against frozen B1/B2 snapshots."""
from __future__ import annotations
import argparse, copy, json
from pathlib import Path
import numpy as np
import torch
from mc_rl.entity_pointer import RecurrentEntityPointerPolicy
from mc_rl.mappo import CentralizedCritic, team_stats_from_info
from mc_rl.nvn_league_env import NvnLeagueEnv
from mc_rl.train_entity_pointer_ppo import compute_gae

ID1 = torch.tensor([1.0, 0.0]); ID2 = torch.tensor([0.0, 1.0])


def make_actor(init: str, adapter: bool):
    m = RecurrentEntityPointerPolicy(hidden=128, heads=4, obs_v2=True, identity_size=2, a2_adapter=adapter)
    ckpt = torch.load(init, map_location="cpu")
    m.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True)
    p.add_argument("--steps", type=int, default=2048)
    p.add_argument("--rollout", type=int, default=256)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--bc-coef", type=float, default=0.05)
    p.add_argument("--freeze-base", action="store_true")
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--swap-sides", action="store_true")
    p.add_argument("--random-sides", action="store_true")
    p.add_argument("--draw-penalty", type=float, default=2.0)
    p.add_argument("--scripted-prob", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=93)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    actor = make_actor(a.init, adapter=True)
    opp = make_actor(a.init, adapter=True)
    if a.freeze_base:
        for name, param in actor.named_parameters():
            if not name.startswith("a2_adapter"):
                param.requires_grad_(False)
    params = [q for q in actor.parameters() if q.requires_grad]
    opt = torch.optim.Adam(params, lr=a.lr)
    critic = CentralizedCritic(obs_dim=717, hidden=256)
    opt_c = torch.optim.Adam(critic.parameters(), lr=a.lr)
    env = NvnLeagueEnv(port=8930)
    base_controllers = {"A1": "learner", "A2": "learner", "B1": "learner", "B2": "learner"}
    opts = {"sizes": {"A": 2, "B": 2},
            "controllers": dict(base_controllers),
            "teamTermination": True, "cooperationReward": True, "swapSides": bool(a.swap_sides),
            "randomSides": bool(a.random_sides)}
    def reset_env(seed):
        scripted = np.random.random() < a.scripted_prob
        controllers = dict(base_controllers)
        if scripted:
            controllers["B1"] = "scripted"
            controllers["B2"] = "scripted"
        o = dict(opts); o["controllers"] = controllers
        ob, inf = env.reset(seed=seed, options=o)
        return ob, inf, not scripted

    obs, info, b_learners = reset_env(a.seed)
    hA = [actor.zero_hidden(1), actor.zero_hidden(1)]
    hB = [opp.zero_hidden(1), opp.zero_hidden(1)]
    total = 0; update = 0
    while total < a.steps:
        obuf=[[],[]]; abuf=[[],[]]; lpbuf=[[],[]]; hbuf=[[],[]]; cbuf=[[],[]]
        rbuf=[]; dbuf=[]; tbuf=[[],[]]; vbuf=[]; tsbuf=[]
        for _ in range(a.rollout):
            acts=[]; logps=[]
            if b_learners:
                with torch.no_grad():
                    bacts=[]
                    for slot, ident in enumerate((ID1, ID2)):
                        ba, _, _, hb = opp.act(obs[2+slot], max_entities=7, hidden=hB[slot], deterministic=False, identity=ident)
                        bacts.append(ba.numpy()); hB[slot] = (hb[0].detach(), hb[1].detach())
            else:
                bacts = [np.zeros(8, dtype=np.int64), np.zeros(8, dtype=np.int64)]
            for slot, ident in enumerate((ID1, ID2)):
                h_in, c_in = hA[slot]
                hbuf[slot].append(h_in.reshape(128).clone()); cbuf[slot].append(c_in.reshape(128).clone())
                act, lp, _, hid = actor.act(obs[slot], max_entities=7, hidden=hA[slot], identity=ident)
                acts.append(act.numpy()); logps.append(float(lp))
                hA[slot] = (hid[0].detach(), hid[1].detach())
                obuf[slot].append(obs[slot]); abuf[slot].append(act.numpy())
                lpbuf[slot].append(logps[-1])
                t = info.get("teacherActionA2" if slot == 1 else "teacherAction")
                tbuf[slot].append(np.asarray(t if t is not None else [0]*8, dtype=np.int64))
            ts = team_stats_from_info(info)
            with torch.no_grad():
                v = float(critic(torch.as_tensor(obs[0], dtype=torch.float32).unsqueeze(0),
                                 torch.as_tensor(obs[1], dtype=torch.float32).unsqueeze(0),
                                 torch.as_tensor(ts, dtype=torch.float32).unsqueeze(0)).squeeze())
            nobs, rew, term, trunc, info = env.step([acts[0], acts[1], bacts[0], bacts[1]])
            rew = float(rew)
            if info.get('timeout') and not info.get('won') and not info.get('lost'):
                rew -= a.draw_penalty
            rbuf.append(rew); dbuf.append(bool(term or trunc)); vbuf.append(v); tsbuf.append(ts); obs = nobs
            total += 1
            if term or trunc:
                obs, info, b_learners = reset_env(a.seed + total)
                hA = [actor.zero_hidden(1), actor.zero_hidden(1)]
                hB = [opp.zero_hidden(1), opp.zero_hidden(1)]
        with torch.no_grad():
            ts = torch.as_tensor(team_stats_from_info(info), dtype=torch.float32).unsqueeze(0)
            boot = float(critic(torch.as_tensor(obs[0], dtype=torch.float32).unsqueeze(0),
                                torch.as_tensor(obs[1], dtype=torch.float32).unsqueeze(0), ts).squeeze())
        adv, ret = compute_gae(np.asarray(rbuf), np.asarray(vbuf + [boot]), np.asarray(dbuf))
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        o = [torch.as_tensor(np.asarray(obuf[s]), dtype=torch.float32) for s in (0,1)]
        ac = [torch.as_tensor(np.asarray(abuf[s]), dtype=torch.long) for s in (0,1)]
        lp = [torch.as_tensor(np.asarray(lpbuf[s]), dtype=torch.float32) for s in (0,1)]
        h = [torch.as_tensor(np.stack(hbuf[s]), dtype=torch.float32) for s in (0,1)]
        c = [torch.as_tensor(np.stack(cbuf[s]), dtype=torch.float32) for s in (0,1)]
        tt = [torch.as_tensor(np.asarray(tbuf[s]), dtype=torch.long) for s in (0,1)]
        ts_t = torch.as_tensor(np.asarray(tsbuf, dtype=np.float32))
        adv_t = torch.as_tensor(adv, dtype=torch.float32); ret_t = torch.as_tensor(ret, dtype=torch.float32)
        n = len(adv)
        for _ in range(a.epochs):
            perm = torch.randperm(n)
            for start in range(0, n, 64):
                idx = perm[start:start+64]
                losses=[]
                for slot, ident in enumerate((ID1, ID2)):
                    out = actor.forward_obs(o[slot][idx], max_entities=7, hidden=(h[slot][idx], c[slot][idx]), identity=ident)
                    dists = [torch.distributions.Categorical(logits=out.target_logits)] + \
                            [torch.distributions.Categorical(logits=x) for x in out.action_logits]
                    logp = torch.zeros(len(idx))
                    for k, d in zip(ac[slot][idx].unbind(-1), dists):
                        logp = logp + d.log_prob(k)
                    ratio = torch.exp(logp - lp[slot][idx])
                    surr = torch.min(ratio*adv_t[idx], torch.clamp(ratio, .8, 1.2)*adv_t[idx])
                    loss = -surr.mean()
                    if slot == 1 and a.bc_coef > 0:
                        tgt = tt[slot][idx]
                        bc = torch.nn.functional.cross_entropy(out.target_logits, tgt[:,0])
                        for j, head in enumerate(out.action_logits):
                            bc = bc + torch.nn.functional.cross_entropy(head, tgt[:,j+1])
                        loss = loss + a.bc_coef * bc
                    losses.append(loss)
                vp = critic(o[0][idx], o[1][idx], ts_t[idx]).squeeze(-1)
                closs = 0.5 * (vp - ret_t[idx]).pow(2).mean()
                loss = sum(losses)/2 + 0.5*closs
                opt.zero_grad(); opt_c.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 0.5)
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                opt.step(); opt_c.step()
        update += 1
        # league snapshot: previous A becomes a B opponent
        if update % 2 == 0:
            opp.load_state_dict(copy.deepcopy(actor.state_dict()))
        print(f"update {update} total {total} reward {sum(rbuf):.1f}", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": actor.state_dict(), "hidden": 128, "obs_v2": True,
                "identity_size": 2, "a2_adapter": True}, out/"policy.pt")
    wins = 0; losses = 0; draws = 0
    for i in range(a.eval_episodes):
        obs, info = env.reset(seed=980000+i, options=opts)
        done=False; hA=[actor.zero_hidden(1), actor.zero_hidden(1)]; hB=[opp.zero_hidden(1), opp.zero_hidden(1)]
        steps=0
        while not done and steps < 300:
            with torch.no_grad():
                bacts=[]
                for slot, ident in enumerate((ID1, ID2)):
                    ba,_,_,hb = opp.act(obs[2+slot], max_entities=7, hidden=hB[slot], deterministic=True, identity=ident)
                    bacts.append(ba.numpy()); hB[slot]=(hb[0],hb[1])
                acts=[]
                for slot, ident in enumerate((ID1, ID2)):
                    aa,_,_,ha = actor.act(obs[slot], max_entities=7, hidden=hA[slot], deterministic=True, identity=ident)
                    acts.append(aa.numpy()); hA[slot]=(ha[0],ha[1])
            obs,_,term,trunc,info = env.step([acts[0],acts[1],bacts[0],bacts[1]])
            done=term or trunc; steps+=1
        if info.get("won"):
            wins += 1
        elif info.get("lost"):
            losses += 1
        else:
            draws += 1
    (out/"eval.json").write_text(json.dumps({"episodes": a.eval_episodes, "wins": wins,
                                             "losses": losses, "draws": draws}, indent=2))
    print("EVAL", json.dumps({"episodes": a.eval_episodes, "wins": wins,
                              "losses": losses, "draws": draws}))
    env.close(); return 0

if __name__ == "__main__":
    raise SystemExit(main())
