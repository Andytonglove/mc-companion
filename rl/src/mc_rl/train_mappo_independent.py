"""CTDE with independent A1/A2 actors, per-agent critics, chunked BPTT, and PFSP pool.

Fixes four MARL failure modes diagnosed in the earlier prototype:
1. Critic warmup + separate critic LR (3e-4) so cold-start critics do not feed
   high-variance noise into warm-started actors on update 1.
2. Contiguous sequence chunks (BPTT) through the LSTM instead of shuffling
   isolated transitions with stale detached hidden states, plus entropy bonus.
3. Symmetric, non-leaking per-agent rewards + timeout draw penalty instead of
   the asymmetric residual ``r2 = team_r - r1``.
4. Real historical OpponentPool with PFSP sampling + scripted opponent mix.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch

from mc_rl.entity_pointer import RecurrentEntityPointerPolicy
from mc_rl.mappo import (
    CentralizedCritic,
    OpponentPool,
    build_multi_env_chunks,
    dual_gate_passes,
    symmetric_agent_rewards,
    team_stats_from_info,
)
from mc_rl.nvn_league_env import NvnLeagueEnv
from mc_rl.train_entity_pointer_ppo import compute_gae

ID1 = torch.tensor([1.0, 0.0])
ID2 = torch.tensor([0.0, 1.0])
IDENTITIES = (ID1, ID2)
# Non-target action head indices:
# 0=forward, 1=strafe, 2=attack, 3=shield, 4=jump, 5=sprint, 6=use
TACTICAL_HEAD_INDICES = (1, 3, 4, 5)
ANCHORED_HEAD_INDICES = (0, 2, 6)


def reset_tactical_heads(
    actor: RecurrentEntityPointerPolicy,
    *,
    head_indices: tuple[int, ...] = TACTICAL_HEAD_INDICES,
    bias_off: float = 1.0,
) -> None:
    """Re-initialize BC-collapsed tactical heads (strafe/shield/jump/sprint).

    BC trained on a non-shielding/non-sprinting scripted teacher collapses these
    heads to p(off) ~ 0.9999, starving PPO of exploration even with KL removed.
    Small weights with a mild off-bias give ~20–27% initial probe rate while
    leaving target-locking, approach, and attack heads completely intact.
    """
    with torch.no_grad():
        for h in head_indices:
            layer = actor.action_heads[h]
            torch.nn.init.normal_(layer.weight, mean=0.0, std=0.01)
            layer.bias.zero_()
            layer.bias[0] = float(bias_off)


def parse_ports(port: int, ports_arg: str) -> list[int]:
    if not ports_arg.strip():
        return [int(port)]
    ports = [int(tok.strip()) for tok in ports_arg.split(",") if tok.strip()]
    if not ports:
        return [int(port)]
    return ports


def save_pair(actors: list[RecurrentEntityPointerPolicy], out_dir: Path, *, ego_centric: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for slot in (0, 1):
        torch.save({
            "state_dict": actors[slot].state_dict(),
            "hidden": actors[slot].hidden,
            "obs_v2": True,
            "ego_centric": ego_centric,
            "identity_size": 2,
            "a2_adapter": actors[slot].a2_adapter is not None,
        }, out_dir / f"a{slot + 1}.pt")


def make_actor(init: str) -> tuple[RecurrentEntityPointerPolicy, dict]:
    ck = torch.load(init, map_location="cpu")
    m = RecurrentEntityPointerPolicy(
        hidden=int(ck.get("hidden", 128)),
        heads=4,
        obs_v2=True,
        identity_size=int(ck.get("identity_size", 2) or 2),
        a2_adapter=bool(ck.get("a2_adapter", True)),
    )
    m.load_state_dict(ck.get("state_dict", ck), strict=False)
    return m, ck


def unroll_chunk(
    actor: RecurrentEntityPointerPolicy,
    obs_seq: torch.Tensor,
    act_seq: torch.Tensor,
    init_hidden: tuple[torch.Tensor, torch.Tensor],
    identity: torch.Tensor,
    *,
    ref: RecurrentEntityPointerPolicy | None = None,
    teacher_seq: torch.Tensor | None = None,
    bc_coef: float = 0.0,
    kl_coef: float = 0.0,
    kl_head_indices: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unroll LSTM forward over one contiguous chunk for true BPTT.

    Returns ``(logp_seq, entropy_seq, kl_mean, bc_mean)`` where ``logp_seq``
    and ``entropy_seq`` have shape ``(T,)``.  When ``kl_head_indices`` is
    provided, KL-to-ref is restricted to ``target_logits`` plus those action
    heads, liberating unlocked tactical heads (strafe/shield/jump/sprint).
    """
    hid = (init_hidden[0].unsqueeze(0), init_hidden[1].unsqueeze(0))
    ref_hid = (init_hidden[0].unsqueeze(0), init_hidden[1].unsqueeze(0))
    logps = []
    entropies = []
    kls = []
    bcs = []
    kl_heads = set(kl_head_indices) if kl_head_indices is not None else None
    for t in range(obs_seq.shape[0]):
        out = actor.forward_obs(obs_seq[t], max_entities=7, hidden=hid, identity=identity)
        hid = out.hidden
        dists = [torch.distributions.Categorical(logits=out.target_logits)] + [
            torch.distributions.Categorical(logits=x) for x in out.action_logits
        ]
        lp = torch.zeros((), dtype=torch.float32)
        ent = torch.zeros((), dtype=torch.float32)
        for k, d in zip(act_seq[t].unbind(-1), dists):
            lp = lp + d.log_prob(k).squeeze(0)
            ent = ent + d.entropy().squeeze(0)
        logps.append(lp)
        entropies.append(ent)
        if kl_coef > 0.0 and ref is not None:
            with torch.no_grad():
                ref_out = ref.forward_obs(obs_seq[t], max_entities=7, hidden=ref_hid, identity=identity)
                ref_hid = ref_out.hidden
            kl = torch.distributions.kl_divergence(
                torch.distributions.Categorical(logits=ref_out.target_logits),
                torch.distributions.Categorical(logits=out.target_logits),
            ).mean()
            for j, (rl, cl) in enumerate(zip(ref_out.action_logits, out.action_logits)):
                if kl_heads is not None and j not in kl_heads:
                    continue
                kl = kl + torch.distributions.kl_divergence(
                    torch.distributions.Categorical(logits=rl),
                    torch.distributions.Categorical(logits=cl),
                ).mean()
            kls.append(kl)
        if bc_coef > 0.0 and teacher_seq is not None:
            tgt = teacher_seq[t]
            bc = torch.nn.functional.cross_entropy(out.target_logits, tgt[0:1])
            for j, head in enumerate(out.action_logits):
                bc = bc + torch.nn.functional.cross_entropy(head, tgt[j + 1:j + 2])
            bcs.append(bc)
    zero = torch.zeros((), dtype=torch.float32)
    return (
        torch.stack(logps),
        torch.stack(entropies),
        torch.stack(kls).mean() if kls else zero,
        torch.stack(bcs).mean() if bcs else zero,
    )


def run_dual_gate(
    envs: list[NvnLeagueEnv],
    executor: ThreadPoolExecutor | None,
    actors: list[RecurrentEntityPointerPolicy],
    anchor: list[RecurrentEntityPointerPolicy],
    base_opts: dict,
    *,
    episodes_per_mode: int = 12,
    seed_base: int = 970000,
) -> dict:
    """Fast parallel dual-gate check against scripted:standard and BC anchor."""
    num_envs = len(envs)
    zero_act = np.zeros(8, dtype=np.int64)
    # Build independent episode tasks across envs for deterministic parallel eval.
    a1_state = {k: v.detach().cpu().clone() for k, v in actors[0].state_dict().items()}
    a2_state = {k: v.detach().cpu().clone() for k, v in actors[1].state_dict().items()}
    b1_state = {k: v.detach().cpu().clone() for k, v in anchor[0].state_dict().items()}
    b2_state = {k: v.detach().cpu().clone() for k, v in anchor[1].state_dict().items()}
    hidden = actors[0].hidden
    a2_adapter = actors[0].a2_adapter is not None

    def make_eval_copy(sd):
        m = RecurrentEntityPointerPolicy(
            hidden=hidden, heads=4, obs_v2=True, identity_size=2, a2_adapter=a2_adapter,
        ).eval()
        m.load_state_dict(sd)
        return m

    def run_shard(env_idx: int, mode: str, ep_indices: list[int]) -> tuple[int, int, int]:
        if not ep_indices:
            return 0, 0, 0
        loc_a = [make_eval_copy(a1_state), make_eval_copy(a2_state)]
        loc_b = [make_eval_copy(b1_state), make_eval_copy(b2_state)] if mode == "anchor" else None
        controllers = (
            {"A1": "learner", "A2": "learner", "B1": "learner", "B2": "learner"}
            if mode == "anchor"
            else {"A1": "learner", "A2": "learner", "B1": "scripted", "B2": "scripted"}
        )
        opts = {**base_opts, "controllers": controllers, "bBehavior": "standard"}
        w = l = d = 0
        for ep in ep_indices:
            obs, _ = envs[env_idx].reset(seed=seed_base + (0 if mode == "standard" else 1000) + ep, options=opts)
            hA_e = [m.zero_hidden(1) for m in loc_a]
            hB_e = [m.zero_hidden(1) for m in loc_b] if loc_b is not None else None
            for _ in range(240):
                with torch.no_grad():
                    acts = []
                    for slot, ident in enumerate(IDENTITIES):
                        aa, _, _, ha = loc_a[slot].act(
                            obs[slot], max_entities=7, hidden=hA_e[slot], deterministic=True, identity=ident,
                        )
                        acts.append(aa.numpy()); hA_e[slot] = ha
                    if loc_b is not None:
                        bacts = []
                        for slot, ident in enumerate(IDENTITIES):
                            ba, _, _, hb = loc_b[slot].act(
                                obs[2 + slot], max_entities=7, hidden=hB_e[slot], deterministic=True, identity=ident,
                            )
                            bacts.append(ba.numpy()); hB_e[slot] = hb
                    else:
                        bacts = [zero_act, zero_act]
                obs, _, term, trunc, info = envs[env_idx].step([acts[0], acts[1], bacts[0], bacts[1]])
                if term or trunc:
                    break
            if info.get("won"):
                w += 1
            elif info.get("lost"):
                l += 1
            else:
                d += 1
        return w, l, d

    results = {}
    for mode in ("standard", "anchor"):
        shards = [[] for _ in range(num_envs)]
        for ep in range(episodes_per_mode):
            shards[ep % num_envs].append(ep)
        if executor is not None:
            parts = list(executor.map(lambda e: run_shard(e, mode, shards[e]), range(num_envs)))
        else:
            parts = [run_shard(0, mode, shards[0])]
        w = sum(p[0] for p in parts)
        l = sum(p[1] for p in parts)
        d = sum(p[2] for p in parts)
        results[mode] = {"wins": w, "losses": l, "draws": d, "wr": w / max(episodes_per_mode, 1)}
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True)
    p.add_argument("--init-a1", default="")
    p.add_argument("--init-a2", default="")
    p.add_argument("--port", type=int, default=8930)
    p.add_argument("--ports", default="", help="Comma-separated bridge TCP ports for parallel envs (e.g. 8930,8931,8932,8933)")
    p.add_argument("--steps", type=int, default=2048)
    p.add_argument("--rollout", type=int, default=256, help="Total env steps per update (split evenly across parallel envs)")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--critic-warmup-updates", type=int, default=4)
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--bc-coef", type=float, default=0.0)
    p.add_argument("--kl-coef", type=float, default=0.1)
    p.add_argument("--unlock-tactical-heads", action="store_true", help="Drop KL on strafe/shield/jump/sprint and soften their collapsed BC logits so PPO can learn real PvP tactics")
    p.add_argument("--tactical-init-bias", type=float, default=1.0, help="Initial off-bias for softened tactical heads (~1.0 -> ~27% probe rate)")
    p.add_argument("--draw-penalty", type=float, default=2.0)
    p.add_argument("--reward-alpha", type=float, default=0.5)
    p.add_argument("--scripted-prob", type=float, default=0.2)
    p.add_argument("--unified-pfsp", action="store_true", help="Include scripted:standard inside the EMA-PFSP pool so sampling adapts automatically if standard win rate dips")
    p.add_argument("--scripted-min-prob", type=float, default=0.20, help="Minimum PFSP sampling floor for scripted:standard when --unified-pfsp is set")
    p.add_argument("--gate-every", type=int, default=0, help="Run parallel dual-gate eval (standard + anchor) every N updates; promotes into pool and updates best/ only on pass")
    p.add_argument("--gate-episodes", type=int, default=12)
    p.add_argument("--gate-standard-min", type=float, default=0.70)
    p.add_argument("--gate-anchor-min", type=float, default=0.50)
    p.add_argument("--pool-update-every", type=int, default=4)
    p.add_argument("--pool-size", type=int, default=16)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--ego-centric", action="store_true")
    p.add_argument("--a-gear", default="default")
    p.add_argument("--b-gear", default="default")
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=94)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)

    init_a1 = a.init_a1 or a.init
    init_a2 = a.init_a2 or a.init
    a1, init_meta = make_actor(init_a1)
    a2, _ = make_actor(init_a2)
    actors = [a1, a2]
    ego_centric = bool(a.ego_centric or init_meta.get("ego_centric", False))
    kl_head_indices = ANCHORED_HEAD_INDICES if a.unlock_tactical_heads else None
    if a.unlock_tactical_heads:
        for actor in actors:
            reset_tactical_heads(actor, bias_off=a.tactical_init_bias)

    # Anchor reference stays fixed at --init for KL regularization and pool anchor.
    refs = [make_actor(a.init)[0], make_actor(a.init)[0]]
    for r in refs:
        r.eval()
        for q in r.parameters():
            q.requires_grad_(False)

    pool = OpponentPool(max_size=a.pool_size)
    pool.add(refs[0].state_dict(), refs[1].state_dict(), label="anchor", pinned=True, min_prob=0.10 if a.unified_pfsp else 0.0)
    if a.unified_pfsp:
        pool.add_scripted("standard", label="scripted:standard", pinned=True, min_prob=a.scripted_min_prob)
    if init_a1 != a.init or init_a2 != a.init:
        pool.add(actors[0].state_dict(), actors[1].state_dict(), label="resume-init", pinned=False)

    critics = [CentralizedCritic(717, 256), CentralizedCritic(717, 256)]
    opts_actor = [torch.optim.Adam(m.parameters(), lr=a.lr) for m in actors]
    opts_critic = [torch.optim.Adam(c.parameters(), lr=a.critic_lr) for c in critics]

    ports = parse_ports(a.port, a.ports)
    num_envs = len(ports)
    steps_per_env = max(1, int(a.rollout) // num_envs)
    envs = [NvnLeagueEnv(port=pt, ego_centric=ego_centric) for pt in ports]
    opps_per_env = [[make_actor(a.init)[0].eval(), make_actor(a.init)[0].eval()] for _ in range(num_envs)]

    base_opts = {
        "sizes": {"A": 2, "B": 2},
        "teamTermination": True,
        "cooperationReward": True,
        "randomSides": True,
        "aGear": a.a_gear,
        "bGear": a.b_gear,
    }

    def prepare_reset(env_idx: int, seed: int):
        if a.unified_pfsp:
            opp_idx, entry = pool.sample_entry(rng)
            if entry["kind"] == "scripted":
                controllers = {"A1": "learner", "A2": "learner", "B1": "scripted", "B2": "scripted"}
                return {**base_opts, "controllers": controllers, "bBehavior": entry["behavior"]}, False, opp_idx, seed
            opps_per_env[env_idx][0].load_state_dict(entry["a1"])
            opps_per_env[env_idx][1].load_state_dict(entry["a2"])
            controllers = {"A1": "learner", "A2": "learner", "B1": "learner", "B2": "learner"}
            return {**base_opts, "controllers": controllers}, True, opp_idx, seed

        use_scripted = float(rng.random()) < a.scripted_prob
        opp_idx = -1
        if use_scripted:
            controllers = {"A1": "learner", "A2": "learner", "B1": "scripted", "B2": "scripted"}
        else:
            opp_idx, s1, s2 = pool.sample(rng)
            opps_per_env[env_idx][0].load_state_dict(s1)
            opps_per_env[env_idx][1].load_state_dict(s2)
            controllers = {"A1": "learner", "A2": "learner", "B1": "learner", "B2": "learner"}
        return {**base_opts, "controllers": controllers}, (not use_scripted), opp_idx, seed

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "metrics.jsonl"

    executor = ThreadPoolExecutor(max_workers=num_envs) if num_envs > 1 else None
    t_start = time.time()
    zero_act = np.zeros(8, dtype=np.int64)

    try:
        reset_specs = [prepare_reset(e, a.seed + e * 10000) for e in range(num_envs)]
        if executor is not None:
            init_res = list(executor.map(
                lambda item: envs[item[0]].reset(seed=item[1][3], options=item[1][0]),
                enumerate(reset_specs),
            ))
        else:
            init_res = [envs[0].reset(seed=reset_specs[0][3], options=reset_specs[0][0])]

        obs_list = [res[0] for res in init_res]
        info_list = [res[1] for res in init_res]
        b_learners = [spec[1] for spec in reset_specs]
        opp_indices = [spec[2] for spec in reset_specs]
        hA = [[m.zero_hidden(1) for m in actors] for _ in range(num_envs)]
        hB = [[m.zero_hidden(1) for m in opps_per_env[e]] for e in range(num_envs)]

        total = 0
        update = 0
        best_gate_score = -1.0
        while total < a.steps:
            obuf = [[[] for _ in range(num_envs)] for _ in (0, 1)]
            abuf = [[[] for _ in range(num_envs)] for _ in (0, 1)]
            lpbuf = [[[] for _ in range(num_envs)] for _ in (0, 1)]
            hbuf = [[[] for _ in range(num_envs)] for _ in (0, 1)]
            cbuf = [[[] for _ in range(num_envs)] for _ in (0, 1)]
            tbuf = [[[] for _ in range(num_envs)] for _ in (0, 1)]
            r1buf = [[] for _ in range(num_envs)]
            r2buf = [[] for _ in range(num_envs)]
            dbuf = [[] for _ in range(num_envs)]
            v1buf = [[] for _ in range(num_envs)]
            v2buf = [[] for _ in range(num_envs)]
            tsbuf = [[] for _ in range(num_envs)]
            ep_wins = ep_losses = ep_draws = 0

            for _ in range(steps_per_env):
                step_actions = []
                for e in range(num_envs):
                    acts = []
                    if b_learners[e]:
                        with torch.no_grad():
                            bacts = []
                            for slot, ident in enumerate(IDENTITIES):
                                ba, _, _, hb = opps_per_env[e][slot].act(
                                    obs_list[e][2 + slot], max_entities=7, hidden=hB[e][slot], identity=ident,
                                )
                                bacts.append(ba.numpy())
                                hB[e][slot] = (hb[0], hb[1])
                    else:
                        bacts = [zero_act, zero_act]
                    for slot, ident in enumerate(IDENTITIES):
                        hi, ci = hA[e][slot]
                        hbuf[slot][e].append(hi.reshape(actors[slot].hidden).clone())
                        cbuf[slot][e].append(ci.reshape(actors[slot].hidden).clone())
                        act, lp, _, hid = actors[slot].act(
                            obs_list[e][slot], max_entities=7, hidden=hA[e][slot], identity=ident,
                        )
                        acts.append(act.numpy())
                        hA[e][slot] = (hid[0], hid[1])
                        obuf[slot][e].append(obs_list[e][slot])
                        abuf[slot][e].append(act.numpy())
                        lpbuf[slot][e].append(float(lp))
                        t = info_list[e].get("teacherActionA2" if slot == 1 else "teacherAction")
                        tbuf[slot][e].append(np.asarray(t if t is not None else [0] * 8, dtype=np.int64))
                    ts = team_stats_from_info(info_list[e])
                    with torch.no_grad():
                        o1 = torch.as_tensor(obs_list[e][0], dtype=torch.float32).unsqueeze(0)
                        o2 = torch.as_tensor(obs_list[e][1], dtype=torch.float32).unsqueeze(0)
                        tst = torch.as_tensor(ts, dtype=torch.float32).unsqueeze(0)
                        v1buf[e].append(float(critics[0](o1, o2, tst).squeeze()))
                        v2buf[e].append(float(critics[1](o1, o2, tst).squeeze()))
                    tsbuf[e].append(ts)
                    step_actions.append([acts[0], acts[1], bacts[0], bacts[1]])

                if executor is not None:
                    step_res = list(executor.map(lambda e: envs[e].step(step_actions[e]), range(num_envs)))
                else:
                    step_res = [envs[0].step(step_actions[0])]

                to_reset = []
                for e, (nobs, team_r, term, trunc, ninfo) in enumerate(step_res):
                    r1, r2 = symmetric_agent_rewards(
                        team_r,
                        ninfo.get("dealtByBot"),
                        ninfo.get("damageByBot"),
                        agents=("A1", "A2"),
                        won=bool(ninfo.get("won")),
                        lost=bool(ninfo.get("lost")),
                        timeout=bool(ninfo.get("timeout")),
                        draw_penalty=a.draw_penalty,
                        alpha=a.reward_alpha,
                    )
                    done = bool(term or trunc)
                    r1buf[e].append(r1); r2buf[e].append(r2); dbuf[e].append(done)
                    obs_list[e] = nobs; info_list[e] = ninfo
                    total += 1
                    if done:
                        won = bool(ninfo.get("won"))
                        lost = bool(ninfo.get("lost"))
                        if won:
                            ep_wins += 1
                        elif lost:
                            ep_losses += 1
                        else:
                            ep_draws += 1
                        if opp_indices[e] >= 0:
                            pool.record_result(opp_indices[e], won=won, draw=(not won and not lost))
                        spec = prepare_reset(e, a.seed + total + e * 10000)
                        to_reset.append((e, spec))

                if to_reset:
                    if executor is not None and len(to_reset) > 1:
                        resets = list(executor.map(
                            lambda item: (item[0], envs[item[0]].reset(seed=item[1][3], options=item[1][0]), item[1]),
                            to_reset,
                        ))
                    else:
                        resets = [
                            (e, envs[e].reset(seed=spec[3], options=spec[0]), spec)
                            for e, spec in to_reset
                        ]
                    for e, (rob, rinf), spec in resets:
                        obs_list[e] = rob; info_list[e] = rinf
                        b_learners[e] = spec[1]; opp_indices[e] = spec[2]
                        hA[e] = [m.zero_hidden(1) for m in actors]
                        hB[e] = [m.zero_hidden(1) for m in opps_per_env[e]]

            # Compute per-env GAE independently, then flatten cleanly across envs.
            adv_all = [[], []]
            ret_all = [[], []]
            for e in range(num_envs):
                with torch.no_grad():
                    ts = torch.as_tensor(team_stats_from_info(info_list[e]), dtype=torch.float32).unsqueeze(0)
                    o1 = torch.as_tensor(obs_list[e][0], dtype=torch.float32).unsqueeze(0)
                    o2 = torch.as_tensor(obs_list[e][1], dtype=torch.float32).unsqueeze(0)
                    b1 = float(critics[0](o1, o2, ts).squeeze())
                    b2 = float(critics[1](o1, o2, ts).squeeze())
                a1_e, rt1_e = compute_gae(np.asarray(r1buf[e]), np.asarray(v1buf[e] + [b1]), np.asarray(dbuf[e]))
                a2_e, rt2_e = compute_gae(np.asarray(r2buf[e]), np.asarray(v2buf[e] + [b2]), np.asarray(dbuf[e]))
                adv_all[0].append(a1_e); ret_all[0].append(rt1_e)
                adv_all[1].append(a2_e); ret_all[1].append(rt2_e)

            adv_cat = [np.concatenate(adv_all[s]) for s in (0, 1)]
            ret_cat = [np.concatenate(ret_all[s]) for s in (0, 1)]
            adv_norm = [(x - x.mean()) / (x.std() + 1e-8) for x in adv_cat]

            o = [torch.as_tensor(np.asarray([x for e in range(num_envs) for x in obuf[s][e]]), dtype=torch.float32) for s in (0, 1)]
            ac = [torch.as_tensor(np.asarray([x for e in range(num_envs) for x in abuf[s][e]]), dtype=torch.long) for s in (0, 1)]
            lp_old = [torch.as_tensor(np.asarray([x for e in range(num_envs) for x in lpbuf[s][e]]), dtype=torch.float32) for s in (0, 1)]
            h = [torch.as_tensor(np.stack([x for e in range(num_envs) for x in hbuf[s][e]]), dtype=torch.float32) for s in (0, 1)]
            c = [torch.as_tensor(np.stack([x for e in range(num_envs) for x in cbuf[s][e]]), dtype=torch.float32) for s in (0, 1)]
            tt = [torch.as_tensor(np.asarray([x for e in range(num_envs) for x in tbuf[s][e]]), dtype=torch.long) for s in (0, 1)]
            ts_t = torch.as_tensor(np.asarray([x for e in range(num_envs) for x in tsbuf[e]]), dtype=torch.float32)
            advt = [torch.as_tensor(x, dtype=torch.float32) for x in adv_norm]
            rett = [torch.as_tensor(x, dtype=torch.float32) for x in ret_cat]

            chunks = build_multi_env_chunks(dbuf, seq_len=a.seq_len)
            warmup = update < a.critic_warmup_updates
            for _ in range(a.epochs):
                order = rng.permutation(len(chunks))
                for ci_idx in order:
                    idx = chunks[int(ci_idx)]
                    idx_t = torch.as_tensor(idx, dtype=torch.long)
                    first = idx[0]
                    for slot in (0, 1):
                        vp = critics[slot](o[0][idx_t], o[1][idx_t], ts_t[idx_t]).squeeze(-1)
                        v_loss = 0.5 * (vp - rett[slot][idx_t]).pow(2).mean()
                        opts_critic[slot].zero_grad()
                        v_loss.backward()
                        torch.nn.utils.clip_grad_norm_(critics[slot].parameters(), 0.5)
                        opts_critic[slot].step()
                        if warmup:
                            continue
                        logp_seq, ent_seq, kl_mean, bc_mean = unroll_chunk(
                            actors[slot],
                            o[slot][idx_t],
                            ac[slot][idx_t],
                            (h[slot][first], c[slot][first]),
                            IDENTITIES[slot],
                            ref=refs[slot] if a.kl_coef > 0 else None,
                            teacher_seq=tt[slot][idx_t] if a.bc_coef > 0 else None,
                            bc_coef=a.bc_coef,
                            kl_coef=a.kl_coef,
                            kl_head_indices=kl_head_indices,
                        )
                        ratio = torch.exp(logp_seq - lp_old[slot][idx_t])
                        surr = torch.min(
                            ratio * advt[slot][idx_t],
                            torch.clamp(ratio, 0.8, 1.2) * advt[slot][idx_t],
                        )
                        a_loss = -surr.mean() - a.ent_coef * ent_seq.mean() + a.kl_coef * kl_mean + a.bc_coef * bc_mean
                        opts_actor[slot].zero_grad()
                        a_loss.backward()
                        torch.nn.utils.clip_grad_norm_(actors[slot].parameters(), 0.5)
                        opts_actor[slot].step()

            update += 1
            gate_info = None
            if (not warmup) and a.gate_every > 0 and update % a.gate_every == 0:
                gate_info = run_dual_gate(
                    envs, executor, actors, refs, base_opts,
                    episodes_per_mode=a.gate_episodes, seed_base=970000 + update * 50,
                )
                std_wr = gate_info["standard"]["wr"]
                anc_wr = gate_info["anchor"]["wr"]
                passed = dual_gate_passes(
                    std_wr, anc_wr,
                    std_min=a.gate_standard_min, anchor_min=a.gate_anchor_min,
                )
                gate_info["passed"] = passed
                if passed:
                    pool.add(actors[0].state_dict(), actors[1].state_dict(), label=f"gated-upd-{update}")
                    score = 0.5 * std_wr + 0.5 * anc_wr
                    if score >= best_gate_score:
                        best_gate_score = score
                        save_pair(actors, out / "best", ego_centric=ego_centric)
                        (out / "best" / "gate.json").write_text(json.dumps({
                            "update": update, "total": total, "score": round(score, 4), **gate_info,
                        }, indent=2))
                # Re-reset training envs cleanly after gate episodes used them.
                reset_specs = [prepare_reset(e, a.seed + total + e * 10000 + 777) for e in range(num_envs)]
                if executor is not None:
                    r_after = list(executor.map(
                        lambda item: envs[item[0]].reset(seed=item[1][3], options=item[1][0]),
                        enumerate(reset_specs),
                    ))
                else:
                    r_after = [envs[0].reset(seed=reset_specs[0][3], options=reset_specs[0][0])]
                for e, (rob, rinf) in enumerate(r_after):
                    obs_list[e] = rob; info_list[e] = rinf
                    b_learners[e] = reset_specs[e][1]; opp_indices[e] = reset_specs[e][2]
                    hA[e] = [m.zero_hidden(1) for m in actors]
                    hB[e] = [m.zero_hidden(1) for m in opps_per_env[e]]
            elif (not warmup) and a.gate_every <= 0 and a.pool_update_every > 0 and update % a.pool_update_every == 0:
                pool.add(actors[0].state_dict(), actors[1].state_dict(), label=f"upd-{update}")
            if a.save_every > 0 and update % a.save_every == 0:
                save_pair(actors, out / f"ckpt-upd-{update}", ego_centric=ego_centric)

            elapsed = time.time() - t_start
            r1_sum = sum(sum(x) for x in r1buf) / num_envs
            r2_sum = sum(sum(x) for x in r2buf) / num_envs
            all_acts = torch.cat([ac[0], ac[1]], dim=0).numpy()
            tac = {
                "strf": round(float((all_acts[:, 2] != 0).mean()), 3),
                "atk": round(float((all_acts[:, 3] == 1).mean()), 3),
                "shld": round(float((all_acts[:, 4] == 1).mean()), 3),
                "jmp": round(float((all_acts[:, 5] == 1).mean()), 3),
                "spr": round(float((all_acts[:, 6] == 1).mean()), 3),
            }
            mode = "warmup" if warmup else "train"
            rec = {
                "update": update, "mode": mode, "total": total, "envs": num_envs,
                "r1_per_env": round(r1_sum, 2), "r2_per_env": round(r2_sum, 2),
                "ep_w": ep_wins, "ep_l": ep_losses, "ep_d": ep_draws,
                "tactics": tac,
                "pool": len(pool), "pool_stats": pool.stats(),
                "elapsed_s": round(elapsed, 1),
                "sps": round(total / max(elapsed, 1e-6), 2),
            }
            if gate_info is not None:
                rec["gate"] = gate_info
            with open(metrics_path, "a") as mf:
                mf.write(json.dumps(rec) + "\n")
            gate_str = ""
            if gate_info is not None:
                gate_str = (
                    f" | GATE std={gate_info['standard']['wins']}/{a.gate_episodes}"
                    f" anc={gate_info['anchor']['wins']}/{a.gate_episodes}"
                    f" {'PASS' if gate_info['passed'] else 'HOLD'}"
                )
            print(
                f"update {update} ({mode}) total {total} r1 {r1_sum:.1f} r2 {r2_sum:.1f} "
                f"ep {ep_wins}W/{ep_losses}L/{ep_draws}D shld={tac['shld']:.2f} spr={tac['spr']:.2f} "
                f"jmp={tac['jmp']:.2f} strf={tac['strf']:.2f} pool {len(pool)} sps {rec['sps']}{gate_str}",
                flush=True,
            )

        save_pair(actors, out, ego_centric=ego_centric)

        # Evaluate against the anchor (initial) policy under randomSides on env 0.
        anchor_opp = [make_actor(a.init)[0].eval(), make_actor(a.init)[0].eval()]
        eval_opts = {
            **base_opts,
            "controllers": {"A1": "learner", "A2": "learner", "B1": "learner", "B2": "learner"},
        }
        wins = losses = draws = 0
        for i in range(a.eval_episodes):
            obs, info = envs[0].reset(seed=990000 + i, options=eval_opts)
            hA_e = [m.zero_hidden(1) for m in actors]
            hB_e = [m.zero_hidden(1) for m in anchor_opp]
            steps = 0
            while True:
                with torch.no_grad():
                    bacts = []
                    for slot, ident in enumerate(IDENTITIES):
                        ba, _, _, hb = anchor_opp[slot].act(
                            obs[2 + slot], max_entities=7, hidden=hB_e[slot], deterministic=True, identity=ident,
                        )
                        bacts.append(ba.numpy()); hB_e[slot] = (hb[0], hb[1])
                    acts = []
                    for slot, ident in enumerate(IDENTITIES):
                        aa, _, _, ha = actors[slot].act(
                            obs[slot], max_entities=7, hidden=hA_e[slot], deterministic=True, identity=ident,
                        )
                        acts.append(aa.numpy()); hA_e[slot] = (ha[0], ha[1])
                obs, _, term, trunc, info = envs[0].step([acts[0], acts[1], bacts[0], bacts[1]])
                steps += 1
                if term or trunc or steps >= 300:
                    break
            if info.get("won"):
                wins += 1
            elif info.get("lost"):
                losses += 1
            else:
                draws += 1
        (out / "eval.json").write_text(json.dumps({
            "episodes": a.eval_episodes, "wins": wins, "losses": losses, "draws": draws,
            "ego_centric": ego_centric, "envs": num_envs, "total_steps": total,
        }, indent=2))
        print("EVAL", json.dumps({"wins": wins, "losses": losses, "draws": draws}))
    finally:
        if executor is not None:
            executor.shutdown(wait=False)
        for env in envs:
            env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
