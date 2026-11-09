"""Collect oracle demos and train/evaluate a BC policy for A (full target lock).

A = TargetLockEnv (8 heads): target + forward + strafe + attack + shield + jump
+ sprint + use.  The bridge performs an exact lookAt on the selected target.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mc_rl.multi_mob_modes import MicroLockEnv, TargetLockEnv
from mc_rl.multi_mob_oracle import oracle_action, oracle_slot

A_NVEC = (5, 3, 3, 2, 2, 2, 2, 3)
B_NVEC = (5, 3, 3, 7, 3, 2, 2, 2, 2, 3)
OBS_DIM = 102
TARGET_HEAD_WEIGHT = 2.0


class BCPolicy(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, nvec=A_NVEC, hidden: int = 128):
        super().__init__()
        self.nvec = tuple(int(n) for n in nvec)
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.heads = nn.ModuleList([nn.Linear(hidden, n) for n in self.nvec])

    def forward(self, obs):
        h = self.trunk(obs)
        return [head(h) for head in self.heads]

    @torch.no_grad()
    def act(self, obs) -> np.ndarray:
        self.eval()
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
        return np.asarray([int(head.argmax(dim=-1).item()) for head in self.forward(x)], dtype=np.int64)


def collect(env, episodes: int, seed: int, path: Path, lock: bool = True):
    obs_rows, act_rows, ep_rows = [], [], []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        done = False
        steps = 0
        while not done and steps < 100:
            action = oracle_action(env.client.entities, lock=lock)
            obs_rows.append(np.asarray(obs, dtype=np.float32))
            act_rows.append(np.asarray(action, dtype=np.int64))
            ep_rows.append(ep)
            obs, reward, done, truncated, info = env.step(action)
            steps += 1
            if truncated:
                break
    data = {
        'obs': np.asarray(obs_rows, dtype=np.float32),
        'actions': np.asarray(act_rows, dtype=np.int64),
        'episodes': np.asarray(ep_rows, dtype=np.int64),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    print(json.dumps({'collect_episodes': episodes, 'samples': len(obs_rows), 'obs_dim': int(data['obs'].shape[1])}))
    return data


def train_bc(data, out_path: Path, nvec, epochs: int = 300, batch_size: int = 64, lr: float = 1e-3):
    obs = torch.as_tensor(data['obs'], dtype=torch.float32)
    actions = torch.as_tensor(data['actions'], dtype=torch.long)
    episodes = np.asarray(data['episodes'])
    unique = sorted(set(episodes.tolist()))
    split = max(1, int(len(unique) * 0.8))
    train_mask = np.isin(episodes, unique[:split])
    val_mask = ~train_mask
    train_ds = TensorDataset(obs[torch.as_tensor(train_mask)], actions[torch.as_tensor(train_mask)])
    val_obs, val_actions = obs[torch.as_tensor(val_mask)], actions[torch.as_tensor(val_mask)]
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    model = BCPolicy(nvec=nvec)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    weights = [TARGET_HEAD_WEIGHT] + [1.0] * (len(nvec) - 1)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            logits = model(xb)
            loss = sum(w * nn.functional.cross_entropy(logit, yb[:, i]) for i, (logit, w) in enumerate(zip(logits, weights)))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(xb)
        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                logits = model(val_obs)
                val_loss = float(sum(w * nn.functional.cross_entropy(logit, val_actions[:, i]) for i, (logit, w) in enumerate(zip(logits, weights))).item())
                accs = [float((logit.argmax(dim=-1) == val_actions[:, i]).float().mean().item()) for i, logit in enumerate(logits)]
            history.append({'epoch': epoch, 'train_loss': round(total / max(1, len(train_ds)), 5), 'val_loss': round(val_loss, 5), 'target_acc': round(accs[0], 4), 'head_acc': [round(a, 4) for a in accs]})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': model.state_dict(), 'obs_dim': OBS_DIM, 'nvec': tuple(nvec), 'history': history}, out_path)
    print(json.dumps({'train_samples': int(len(train_ds)), 'val_samples': int(len(val_obs)), 'history': history[-3:]}))
    return model, history


def load_policy(path: Path) -> BCPolicy:
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    model = BCPolicy(obs_dim=int(ckpt.get('obs_dim', OBS_DIM)), nvec=ckpt.get('nvec', A_NVEC))
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model


def evaluate(model: BCPolicy, env, episodes: int, seed: int, out_path: Path):
    rows = []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        done = False
        steps = 0
        correct = total = masked = 0
        ally_attempts = 0
        self_hp = 0.0
        alive = -1
        while not done and steps < 100:
            oracle = oracle_slot(env.client.entities)
            action = model.act(obs)
            if oracle > 0:
                total += 1
                correct += int(int(action[0]) == oracle)
            obs, reward, done, truncated, info = env.step(action)
            steps += 1
            masked += int(bool(info.get('targetMasked')))
            ally_attempts = int(info.get('allyAttackAttempts', ally_attempts) or ally_attempts)
            self_hp = float(info.get('selfHealth', 0.0) or 0.0)
            alive = int(info.get('alive', -1))
            if truncated:
                break
        rows.append({
            'win': alive == 0 and self_hp > 0,
            'steps': steps,
            'selfHP': self_hp,
            'alive': alive,
            'target_correct': correct,
            'target_total': total,
            'target_acc': round(correct / total, 4) if total else None,
            'targetMasked': masked,
            'allyAttackAttempts': ally_attempts,
        })
    wins = sum(1 for r in rows if r['win'])
    correct = sum(r['target_correct'] for r in rows)
    total = sum(r['target_total'] for r in rows)
    result = {
        'episodes': episodes,
        'wins': wins,
        'target_acc': round(correct / total, 4) if total else None,
        'target_correct': correct,
        'target_total': total,
        'targetMasked': sum(r['targetMasked'] for r in rows),
        'allyAttackAttempts': sum(r['allyAttackAttempts'] for r in rows),
        'mean_steps': round(sum(r['steps'] for r in rows) / len(rows), 2),
        'mean_selfHP': round(sum(r['selfHP'] for r in rows) / len(rows), 2),
        'rows': rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--action-mode', choices=('a', 'b'), default='a')
    parser.add_argument('--mode', choices=('collect', 'train', 'eval', 'all'), default='all')
    parser.add_argument('--port', type=int, default=8912)
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--eval-episodes', type=int, default=20)
    parser.add_argument('--seed', type=int, default=10000)
    parser.add_argument('--eval-seed', type=int, default=20000)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if args.action_mode == 'a':
        env_cls, nvec, lock = TargetLockEnv, A_NVEC, True
    else:
        env_cls, nvec, lock = MicroLockEnv, B_NVEC, False
    data_path = out / 'demos.npz'
    policy_path = out / 'bc.pt'
    data = None
    if args.mode in ('collect', 'all'):
        env = env_cls(port=args.port)
        try:
            data = collect(env, args.episodes, args.seed, data_path, lock=lock)
        finally:
            env.close()
    if args.mode in ('train', 'all'):
        if data is None:
            data = np.load(data_path)
        train_bc(data, policy_path, nvec, epochs=args.epochs)
    if args.mode in ('eval', 'all'):
        model = load_policy(policy_path)
        env = env_cls(port=args.port)
        try:
            evaluate(model, env, args.eval_episodes, args.eval_seed, out / 'eval.json')
        finally:
            env.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
