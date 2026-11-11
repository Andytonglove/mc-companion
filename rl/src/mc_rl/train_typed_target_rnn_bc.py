"""Recurrent BC for TypedTargetLockEnv (334-d obs, 8 target-lock heads)."""
from __future__ import annotations
import argparse
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv

OBS_SIZE = 334
ACTION_NVEC = [5, 3, 3, 2, 2, 2, 2, 3]

class _Dummy(gym.Env):
    observation_space = gym.spaces.Box(-1.0, 1.0, (OBS_SIZE,), np.float32)
    action_space = gym.spaces.MultiDiscrete(ACTION_NVEC)
    metadata = {"render_modes": []}
    def reset(self, *, seed=None, options=None):
        return np.zeros(OBS_SIZE, dtype=np.float32), {}
    def step(self, action):
        return np.zeros(OBS_SIZE, dtype=np.float32), 0.0, True, False, {}

def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--epochs', type=int, default=120)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--seed', type=int, default=7)
    a = p.parse_args()
    data = np.load(a.dataset)
    observations = np.asarray(data['observations'], dtype=np.float32)
    actions = np.asarray(data['actions'], dtype=np.int64)
    episode_ids = np.asarray(data['episodeIds'])
    episodes = []
    for eid in np.unique(episode_ids):
        m = episode_ids == eid
        episodes.append((observations[m], actions[m]))
    torch.manual_seed(a.seed)
    vec = DummyVecEnv([lambda: _Dummy()])
    model = RecurrentPPO('MlpLstmPolicy', vec,
        policy_kwargs={'net_arch': [128, 128], 'lstm_hidden_size': a.hidden, 'n_lstm_layers': 1},
        device='cpu', seed=a.seed)
    policy = model.policy
    opt = torch.optim.Adam(policy.parameters(), lr=a.lr)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, a.epochs + 1):
        total = 0.0; correct = 0; count = 0
        order = np.random.permutation(len(episodes))
        for idx in order:
            obs, act = episodes[idx]
            obs_t = torch.as_tensor(obs[None, :, :], dtype=torch.float32)
            act_t = torch.as_tensor(act, dtype=torch.int64)
            starts = torch.zeros((1, len(obs)), dtype=torch.float32)
            starts[0, 0] = 1.0
            states = (torch.zeros((1, 1, a.hidden)), torch.zeros((1, 1, a.hidden)))
            features = policy.extract_features(obs_t)
            latent, _ = policy._process_sequence(features, states, starts, policy.lstm_actor)
            latent = policy.mlp_extractor.forward_actor(latent)
            dist = policy._get_action_dist_from_latent(latent)
            loss = -dist.log_prob(act_t).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5); opt.step()
            total += float(loss.item()) * len(obs); count += len(obs)
            pred = dist.get_actions(deterministic=True)
            correct += int((pred == act_t).all(dim=-1).sum().item())
        if epoch % 10 == 0 or epoch == a.epochs:
            print(f'epoch {epoch}/{a.epochs} loss={total/count:.4f} joint={correct/count:.3f}', flush=True)
    model.save(str(out / 'rnn_bc.zip'))
    (out / 'metrics.json').write_text(f'{{"epochs": {a.epochs}, "transitions": {count}, "joint": {correct/count:.4f}}}\n')
    vec.close()
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
