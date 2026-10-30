"""Recurrent behaviour cloning for combat demonstrations.

RecurrentPPO cannot warm-start from the MLP BC container: its actor runs
LSTM(88) -> MLP(64) -> action head, while the BC's first layer is 88 -> 64.
This script trains that exact recurrent actor on episode sequences, then
exports a RecurrentPPO model that can be fine-tuned with PPO.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv

OBS_SIZE = 170
ACTION_NVEC = [3, 3, 7, 3, 2, 2, 2, 2, 3]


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
    p.add_argument('--run-dir', required=True)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--learning-rate', type=float, default=1e-3)
    p.add_argument('--hidden', type=int, default=64)
    p.add_argument('--seed', type=int, default=7)
    args = p.parse_args()

    data = np.load(args.dataset, allow_pickle=True)
    observations = np.asarray(data['observations'], dtype=np.float32)
    actions = np.asarray(data['actions'], dtype=np.int64)
    episode_ids = np.asarray(data['episodeIds'])
    episodes = []
    for episode_id in np.unique(episode_ids):
        mask = episode_ids == episode_id
        episodes.append((observations[mask], actions[mask]))

    torch.manual_seed(args.seed)
    vec = DummyVecEnv([lambda: _Dummy()])
    model = RecurrentPPO(
        'MlpLstmPolicy', vec,
        policy_kwargs={'net_arch': [64, 64], 'lstm_hidden_size': args.hidden, 'n_lstm_layers': 1},
        device='cpu', seed=args.seed,
    )
    policy = model.policy
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.learning_rate)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        total = 0.0
        correct = 0
        count = 0
        order = np.random.permutation(len(episodes))
        for index in order:
            obs, act = episodes[index]
            obs_t = torch.as_tensor(obs[None, :, :], dtype=torch.float32)
            act_t = torch.as_tensor(act, dtype=torch.int64)
            starts = torch.zeros((1, len(obs)), dtype=torch.float32)
            starts[0, 0] = 1.0
            states = (
                torch.zeros((1, 1, args.hidden)),
                torch.zeros((1, 1, args.hidden)),
            )
            features = policy.extract_features(obs_t)
            latent, _ = policy._process_sequence(features, states, starts, policy.lstm_actor)
            latent = policy.mlp_extractor.forward_actor(latent)
            distribution = policy._get_action_dist_from_latent(latent)
            loss = -distribution.log_prob(act_t).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            total += float(loss.item()) * len(obs)
            predicted = distribution.get_actions(deterministic=True)
            correct += int((predicted == act_t).all(dim=-1).sum().item())
            count += len(obs)
        print(f'epoch {epoch}/{args.epochs} loss={total/count:.4f} joint={correct/count:.3f}', flush=True)

    model.save(str(run_dir / 'rnn_bc.zip'))
    (run_dir / 'metrics.json').write_text(
        f'{{"epochs": {args.epochs}, "transitions": {count}, "joint": {correct/count:.4f}}}\n'
    )
    vec.close()
    print(f'saved {run_dir / "rnn_bc.zip"}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
