"""Train a type-conditioned 170-dim policy and evaluate the requested matrix."""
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

LOAD = {"weapon": "iron_sword", "shield": False, "armor": "none"}
OBS = []; ACT = []

skeleton = RecurrentPPO.load("runs/combat-snn-skeleton-arrow-final/policy.zip", device="cpu")
zombie = skeleton  # old zombie model is 88-dim; use the 92-dim skeleton teacher
pvp = PPO.load("runs/combat-selfplay-full20-bcppo/policy.zip", device="cpu")

def collect_mob(opponent: str, teacher, episodes: int = 5):
    env = MaskedCombatEnv("http://127.0.0.1:8890", task="combat", loadout=LOAD)
    for i in range(episodes):
        obs, info = env.reset(seed=91000 + i, options={"task": "combat", "opponent": opponent})
        state = None; start = np.ones((1,), dtype=bool); done = False; n = 0
        while not done and n < 100:
            if isinstance(teacher, RecurrentPPO):
                act, state = teacher.predict(obs, state=state, episode_start=start, deterministic=True)
                start = np.zeros((1,), dtype=bool)
            else:
                act, _ = teacher.predict(obs, deterministic=True)
            OBS.append(np.concatenate([obs, type_vector(opponent)]))
            ACT.append(np.asarray(act, dtype=np.int64))
            obs, r, term, trunc, info = env.step(act); done = term or trunc; n += 1
    env.close()

for opp, teacher in (("zombie", zombie), ("skeleton", skeleton), ("cow", skeleton)):
    collect_mob(opp, teacher)

for i in range(5):
    env = SelfPlayEnv(port=8899); obs, info = env.reset(seed=92000 + i); done = False; n = 0
    while not done and n < 300:
        act, _ = pvp.predict(obs, deterministic=True)
        OBS.append(np.concatenate([map_observation(obs), type_vector("player")]))
        ACT.append(np.asarray(act, dtype=np.int64))
        obs, r, term, trunc, info = env.step(act); done = term or trunc; n += 1
    env.close()

print("samples", len(OBS), flush=True)
x = torch.as_tensor(np.asarray(OBS, dtype=np.float32)); y = torch.as_tensor(np.asarray(ACT, dtype=np.int64))
model = Policy(obs_dim=170); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for epoch in range(80):
    logits = model(x); loss = sum(nn.functional.cross_entropy(logits[h], y[:, h]) for h in range(9))
    opt.zero_grad(); loss.backward(); opt.step()
    if (epoch + 1) % 20 == 0: print("epoch", epoch + 1, round(float(loss.detach()), 3), flush=True)
torch.save(model.state_dict(), "runs/typed-matrix-policy.pt")

rows = {}
for opp in ("zombie", "skeleton", "cow"):
    env = TypedCombatEnv("http://127.0.0.1:8890", task="combat", loadout=LOAD, opponent=opp)
    w = 0
    for i in range(10):
        obs, info = env.reset(seed=93000 + i, options={"task": "combat", "opponent": opp}); done = False; n = 0
        while not done and n < 100:
            obs, r, term, trunc, info = env.step(model.act(obs)); done = term or trunc; n += 1
        w += int(info.get("reason") == "kill" and float(obs[0]) * 20 > 0)
    env.close(); rows[opp] = w
# player
env = TypedSelfPlayEnv(port=8899); w = 0
for i in range(10):
    obs, info = env.reset(seed=94000 + i); done = False; n = 0
    while not done and n < 300:
        obs, r, term, trunc, info = env.step(model.act(obs)); done = term or trunc; n += 1
    w += int(info.get("bDied", False))
env.close(); rows["player"] = w
print("matrix", rows, flush=True)
open("runs/typed-matrix-eval.txt", "w").write(str(rows) + "\n")
