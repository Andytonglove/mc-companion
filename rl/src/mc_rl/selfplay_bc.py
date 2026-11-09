"""BC prior for self-play: scripted teacher -> MLP multi-head policy."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .env import ACTION_NVEC_COMBAT
from .action_bins import pitch_head, yaw_head
from .selfplay_env import SelfPlayEnv
from .selfplay_unified_env import SelfPlayUnifiedEnv

N_HEADS = len(ACTION_NVEC_COMBAT)


def teacher_action(obs: np.ndarray) -> np.ndarray:
    action = np.zeros(N_HEADS, dtype=np.int64)
    yaw = float(obs[3]) * np.pi
    pitch = float(obs[4]) * (np.pi / 2)
    dist = float(obs[2]) * 12.0
    action[0] = 1 if dist > 2.4 else 0
    action[2] = yaw_head(yaw)
    action[3] = pitch_head(pitch)
    if obs[13] > 0.5 and abs(yaw) < 0.35:
        action[4] = 1
    action[7] = 1
    return action


class Policy(nn.Module):
    def __init__(self, obs_dim: int = 40):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        self.heads = nn.ModuleList([nn.Linear(128, n) for n in ACTION_NVEC_COMBAT])

    def forward(self, x):
        h = self.body(x)
        return [head(h) for head in self.heads]

    def act(self, obs):
        with torch.no_grad():
            logits = self(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return np.array([int(torch.argmax(x, dim=-1).item()) for x in logits], dtype=np.int64)


def collect(episodes: int, ports: list[int], obs92: bool = False):
    obs_rows = []
    act_rows = []
    wins = 0
    for i in range(episodes):
        env = SelfPlayUnifiedEnv(port=ports[i % len(ports)]) if obs92 else SelfPlayEnv(port=ports[i % len(ports)])
        obs, info = env.reset(seed=10000 + i)
        done = False
        steps = 0
        while not done and steps < 40:
            action = teacher_action(env.last_raw if obs92 else obs)
            obs_rows.append(obs.copy())
            act_rows.append(action.copy())
            obs, _, done, trunc, info = env.step(action)
            done = done or trunc
            steps += 1
        wins += int(info.get('oppHealth', 20) <= 0 or (done and steps <= 10))
        env.close()
        if (i + 1) % 10 == 0:
            print('collect', i + 1, 'wins', wins, flush=True)
    return np.asarray(obs_rows, dtype=np.float32), np.asarray(act_rows, dtype=np.int64), wins


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--episodes', type=int, default=100)
    p.add_argument('--ports', default='8899,8900')
    p.add_argument('--run-dir', default='runs/selfplay-bc-passive6')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--eval', type=int, default=10)
    p.add_argument('--obs92', action='store_true')
    args = p.parse_args()
    run_dir = Path(args.run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    ports = [int(x) for x in args.ports.split(',')]
    obs, actions, wins = collect(args.episodes, ports, args.obs92)
    np.savez_compressed(run_dir / 'dataset.npz', observations=obs, actions=actions)
    print('dataset', obs.shape, 'teacher wins', wins, '/', args.episodes)
    model = Policy(obs_dim=92 if args.obs92 else 40)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.as_tensor(obs)
    ys = [torch.as_tensor(actions[:, i]) for i in range(N_HEADS)]
    for epoch in range(args.epochs):
        logits = model(x)
        loss = sum(nn.functional.cross_entropy(logits[i], ys[i]) for i in range(N_HEADS))
        opt.zero_grad(); loss.backward(); opt.step()
        if (epoch + 1) % 10 == 0:
            print('epoch', epoch + 1, 'loss', round(float(loss.detach()), 3), flush=True)
    torch.save(model.state_dict(), run_dir / 'bc.pt')
    # Evaluate BC.
    eval_wins = 0
    rows = []
    for i in range(args.eval):
        env = SelfPlayUnifiedEnv(port=ports[i % len(ports)]) if args.obs92 else SelfPlayEnv(port=ports[i % len(ports)])
        o, info = env.reset(seed=20000 + i)
        done = False; n = 0
        while not done and n < 200:
            o, r, term, trunc, info = env.step(model.act(o))
            done = term or trunc; n += 1
        hp = float(o[0]) * 20; op = float(o[1]) * 20
        eval_wins += int(info.get('oppHealth', 20) <= 0 or (done and n < 10))
        rows.append((round(hp, 1), round(op, 1), n))
        env.close()
    print('BC eval', rows, 'wins', eval_wins)
    (run_dir / 'eval.txt').write_text(f'bc wins {eval_wins}/{args.eval}\n{rows}\n')


if __name__ == '__main__':
    main()
