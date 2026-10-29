"""Mixed BC with entity-type one-hot + traits (170-dim observations)."""
from __future__ import annotations

import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from torch import nn

from .entity_types import type_vector
from .mask import MaskedCombatEnv
from .selfplay_bc import Policy
from .selfplay_env import SelfPlayEnv
from .selfplay_unified_env import map_observation
from .typed_envs import TypedCombatEnv, TypedSelfPlayEnv

LOADOUT = {"weapon": "iron_sword", "shield": False, "armor": "none"}
OBS = []; ACT = []

mob_teacher = RecurrentPPO.load("runs/combat-snn-skeleton-arrow-final/policy.zip", device="cpu")
mob_env = MaskedCombatEnv("http://127.0.0.1:8890", task="combat", loadout=LOADOUT)
for i in range(2):
    obs, info = mob_env.reset(seed=81000 + i, options={"task": "combat", "opponent": "skeleton"})
    lstm = None; start = np.ones((1,), dtype=bool); done = False; n = 0
    while not done and n < 100:
        act, lstm = mob_teacher.predict(obs, state=lstm, episode_start=start, deterministic=True)
        start = np.zeros((1,), dtype=bool)
        OBS.append(np.concatenate([obs, type_vector("skeleton")]))
        ACT.append(np.asarray(act, dtype=np.int64))
        obs, r, term, trunc, info = mob_env.step(act); done = term or trunc; n += 1
mob_env.close()

pvp_teacher = PPO.load("runs/combat-selfplay-full20-bcppo/policy.zip", device="cpu")
for i in range(2):
    env = SelfPlayEnv(port=8899)
    obs, info = env.reset(seed=82000 + i); done = False; n = 0
    while not done and n < 300:
        act, _ = pvp_teacher.predict(obs, deterministic=True)
        OBS.append(np.concatenate([map_observation(obs), type_vector("player")]))
        ACT.append(np.asarray(act, dtype=np.int64))
        obs, r, term, trunc, info = env.step(act); done = term or trunc; n += 1
    env.close()

print("samples", len(OBS), flush=True)
x = torch.as_tensor(np.asarray(OBS, dtype=np.float32)); y = torch.as_tensor(np.asarray(ACT, dtype=np.int64))
model = Policy(obs_dim=170); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for epoch in range(120):
    logits = model(x); loss = sum(nn.functional.cross_entropy(logits[h], y[:, h]) for h in range(9))
    opt.zero_grad(); loss.backward(); opt.step()
    if (epoch + 1) % 20 == 0: print("epoch", epoch + 1, round(float(loss.detach()), 3), flush=True)
torch.save(model.state_dict(), "runs/typed-mixed-bc.pt")

w = 0
for i in range(2):
    env = TypedSelfPlayEnv(port=8899); obs, info = env.reset(seed=83000 + i); done = False; n = 0
    while not done and n < 300:
        obs, r, term, trunc, info = env.step(model.act(obs)); done = term or trunc; n += 1
    w += int(info.get("bDied", False)); env.close()
print("pvp wins", w, "/10")

w2 = 0
env = TypedCombatEnv("http://127.0.0.1:8890", task="combat", loadout=LOADOUT, opponent="skeleton")
for i in range(2):
    obs, info = env.reset(seed=84000 + i, options={"task": "combat", "opponent": "skeleton"}); done = False; n = 0
    while not done and n < 100:
        obs, r, term, trunc, info = env.step(model.act(obs)); done = term or trunc; n += 1
    w2 += int(info.get("reason") == "kill" and float(obs[0]) * 20 > 0)
env.close()
print("skeleton wins", w2, "/10")
