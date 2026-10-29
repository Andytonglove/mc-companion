"""Mixed 92-dim BC from a mob teacher and a PvP teacher."""
from __future__ import annotations

import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from stable_baselines3 import PPO
from torch import nn

from .mask import MaskedCombatEnv
from .selfplay_bc import Policy
from .selfplay_env import SelfPlayEnv
from .selfplay_unified_env import SelfPlayUnifiedEnv, map_observation

LOADOUT = {"weapon": "iron_sword", "shield": False, "armor": "none"}
obs_rows = []; act_rows = []

# Mob teacher: the 92-dim skeleton RNN policy.
mob_teacher = RecurrentPPO.load("runs/combat-snn-skeleton-arrow-final/policy.zip", device="cpu")
mob_env = MaskedCombatEnv("http://127.0.0.1:8890", task="combat", loadout=LOADOUT)
for i in range(30):
    obs, info = mob_env.reset(seed=71000 + i, options={"task": "combat", "opponent": "skeleton"})
    lstm = None; start = np.ones((1,), dtype=bool); done = False; n = 0
    while not done and n < 100:
        act, lstm = mob_teacher.predict(obs, state=lstm, episode_start=start, deterministic=True)
        start = np.zeros((1,), dtype=bool)
        obs_rows.append(obs.copy()); act_rows.append(np.asarray(act, dtype=np.int64))
        obs, r, term, trunc, info = mob_env.step(act); done = term or trunc; n += 1
mob_env.close()

# PvP teacher: 40-dim full20 BC-PPO; labels are mapped to 92 dims.
pvp_teacher = PPO.load("runs/combat-selfplay-full20-bcppo/policy.zip", device="cpu")
for i in range(30):
    env = SelfPlayEnv(port=8899)
    obs, info = env.reset(seed=72000 + i); done = False; n = 0
    while not done and n < 300:
        act, _ = pvp_teacher.predict(obs, deterministic=True)
        obs_rows.append(map_observation(obs)); act_rows.append(np.asarray(act, dtype=np.int64))
        obs, r, term, trunc, info = env.step(act); done = term or trunc; n += 1
    env.close()

print("samples", len(obs_rows), flush=True)
x = torch.as_tensor(np.asarray(obs_rows, dtype=np.float32))
y = torch.as_tensor(np.asarray(act_rows, dtype=np.int64))
model = Policy(obs_dim=92); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for epoch in range(120):
    logits = model(x)
    loss = sum(nn.functional.cross_entropy(logits[h], y[:, h]) for h in range(9))
    opt.zero_grad(); loss.backward(); opt.step()
    if (epoch + 1) % 20 == 0: print("epoch", epoch + 1, round(float(loss.detach()), 3), flush=True)
torch.save(model.state_dict(), "runs/unified-bc-mixed.pt")

# Evaluate PvP.
w = 0
for i in range(10):
    env = SelfPlayUnifiedEnv(port=8899); obs, info = env.reset(seed=73000 + i); done = False; n = 0
    while not done and n < 300:
        obs, r, term, trunc, info = env.step(model.act(obs)); done = term or trunc; n += 1
    w += int(info.get("bDied", False)); env.close()
print("pvp wins", w, "/10")

# Evaluate skeleton.
w2 = 0
env = MaskedCombatEnv("http://127.0.0.1:8890", task="combat", loadout=LOADOUT)
for i in range(10):
    obs, info = env.reset(seed=74000 + i, options={"task": "combat", "opponent": "skeleton"}); done = False; n = 0
    while not done and n < 100:
        obs, r, term, trunc, info = env.step(model.act(obs)); done = term or trunc; n += 1
    w2 += int(info.get("reason") == "kill" and float(obs[0]) * 20 > 0)
env.close()
print("skeleton wins", w2, "/10")
