"""Shared trunk + mob/PvP heads; distill from per-domain teachers."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .entity_types import type_vector
from .env import ACTION_NVEC_COMBAT
from .selfplay_bc import Policy
from .typed_envs import TypedCombatEnv, TypedSelfPlayEnv

N_HEADS = len(ACTION_NVEC_COMBAT)
SUM_HEADS = sum(ACTION_NVEC_COMBAT)
LOAD = {"weapon": "iron_sword", "shield": False, "armor": "none"}

class SharedTrunk(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(170, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        self.mob = nn.Linear(128, SUM_HEADS)
        self.pvp = nn.Linear(128, SUM_HEADS)

    def forward(self, x):
        h = self.trunk(x)
        return self.mob(h), self.pvp(h)

    def act(self, obs, kind):
        with torch.no_grad():
            mob, pvp = self(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        logits = mob if kind == "mob" else pvp
        out = []; off = 0
        for size in ACTION_NVEC_COMBAT:
            out.append(int(torch.argmax(logits[:, off:off+size], dim=-1).item())); off += size
        return np.asarray(out, dtype=np.int64)

# Mob data + labels.
m = np.load("runs/demos-snn-skeleton-arrow-1/demonstrations.npz", allow_pickle=True)
mo = np.concatenate([m["observations"], np.tile(type_vector("skeleton"), (len(m["observations"]), 1))], axis=1)
ma = torch.as_tensor(m["actions"], dtype=torch.int64)

# PvP data; labels from the 92-dim DAgger teacher (7/10 full20).
p = np.load("runs/selfplay-bc92-passive6/dataset.npz", allow_pickle=True)
pvp_teacher = Policy(obs_dim=92)
pvp_teacher.load_state_dict(torch.load("runs/combat-selfplay-92-dagger/policy.pt", map_location="cpu")); pvp_teacher.eval()
po = np.concatenate([p["observations"], np.tile(type_vector("player"), (len(p["observations"]), 1))], axis=1)
pa = torch.as_tensor([pvp_teacher.act(o) for o in p["observations"]], dtype=torch.int64)

xm = torch.as_tensor(mo, dtype=torch.float32)
xp = torch.as_tensor(po, dtype=torch.float32)
model = SharedTrunk(); opt = torch.optim.Adam(model.parameters(), lr=1e-3)

def split_loss(logits, y):
    off = 0; parts = []
    for h, size in enumerate(ACTION_NVEC_COMBAT):
        parts.append(nn.functional.cross_entropy(logits[:, off:off+size], y[:, h])); off += size
    return sum(parts)

for epoch in range(150):
    mob_logits, _ = model(xm)
    _, pvp_logits = model(xp)
    loss = split_loss(mob_logits, ma) + split_loss(pvp_logits, pa)
    opt.zero_grad(); loss.backward(); opt.step()
    if (epoch + 1) % 25 == 0: print("epoch", epoch + 1, round(float(loss.detach()), 3), flush=True)
torch.save(model.state_dict(), "runs/shared-trunk.pt")

# Evaluation matrix.
res = {}
for opp in ("zombie", "skeleton", "cow"):
    env = TypedCombatEnv("http://127.0.0.1:8890", task="combat", loadout=LOAD, opponent=opp)
    w = 0
    for i in range(10):
        o, info = env.reset(seed=96000+i, options={"task": "combat", "opponent": opp}); done = False; n = 0
        while not done and n < 100:
            o, r, term, trunc, info = env.step(model.act(o, "mob")); done = term or trunc; n += 1
        w += int(info.get("reason") == "kill" and float(o[0])*20 > 0)
    env.close(); res[opp] = w
env = TypedSelfPlayEnv(port=8899); w = 0
for i in range(10):
    o, info = env.reset(seed=97000+i); done = False; n = 0
    while not done and n < 300:
        o, r, term, trunc, info = env.step(model.act(o, "pvp")); done = term or trunc; n += 1
    w += int(info.get("bDied", False))
env.close(); res["player"] = w
print("matrix", res, flush=True)
open("runs/shared-trunk-eval.txt", "w").write(str(res) + "\n")
