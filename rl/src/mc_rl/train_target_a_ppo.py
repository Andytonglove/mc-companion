"""A-mode PPO fine-tune: BC prior from oracle demos, then PPO in TargetLockEnv."""
from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback
from torch import nn

from mc_rl.multi_mob_modes import TargetLockEnv
from mc_rl.multi_mob_oracle import oracle_slot

N_VEC = (5, 3, 3, 2, 2, 2, 2, 3)


class OracleChoiceReward(gym.Wrapper):
    """Small bonus for keeping the oracle target; penalty for friendly-fire attempts."""

    def __init__(self, env, choice_bonus: float = 0.15, ally_penalty: float = 1.0, target_masked_penalty: float = 1.0):
        super().__init__(env)
        self.choice_bonus = choice_bonus
        self.ally_penalty = ally_penalty
        self.target_masked_penalty = target_masked_penalty
        self._ally_attempts = 0

    def reset(self, **kwargs):
        self._ally_attempts = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        oracle = oracle_slot(self.env.client.entities)
        obs, reward, done, truncated, info = self.env.step(action)
        if oracle > 0 and int(np.asarray(action).reshape(-1)[0]) == oracle:
            reward += self.choice_bonus
        current = int(info.get('allyAttackAttempts', 0) or 0)
        if current > self._ally_attempts:
            reward -= self.ally_penalty * (current - self._ally_attempts)
        self._ally_attempts = current
        if info.get('targetMasked'):
            reward -= self.target_masked_penalty
        return obs, reward, done, truncated, info



class TaskOutcomeReward(gym.Wrapper):
    """Task-outcome reward only: no oracle choice/hit reward.

    Extra credit assignment: damage/kill on the *chosen* target gets a small
    bonus, so the target head's causal contribution is less diluted by the
    total damage sum.  Still outcome-based; no oracle labels.
    """

    def __init__(self, env, target_credit: float = 0.10, clear_bonus: float = 5.0,
                 ally_penalty: float = 1.0, target_masked_penalty: float = 1.0):
        super().__init__(env)
        self.target_credit = target_credit
        self.clear_bonus = clear_bonus
        self.ally_penalty = ally_penalty
        self.target_masked_penalty = target_masked_penalty
        self._ally_attempts = 0
        self._cleared = False

    def reset(self, **kwargs):
        self._ally_attempts = 0
        self._cleared = False
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        selected = int(info.get('selectedTarget', 0) or 0)
        damages = info.get('damageByTarget') or {}
        kills = [int(k) for k in (info.get('kills') or [])]
        if selected > 0:
            index = selected - 1
            dealt = damages.get(str(index), damages.get(index, 0.0))
            reward += self.target_credit * float(dealt or 0.0)
            if index in kills:
                reward += 1.0
        if info.get('alive') == 0 and not self._cleared:
            reward += self.clear_bonus
            self._cleared = True
        current = int(info.get('allyAttackAttempts', 0) or 0)
        if current > self._ally_attempts:
            reward -= self.ally_penalty * (current - self._ally_attempts)
        self._ally_attempts = current
        if info.get('targetMasked'):
            reward -= self.target_masked_penalty
        return obs, reward, done, truncated, info

def pretrain_policy(model: PPO, demos_path: Path, epochs: int = 200, batch_size: int = 64, lr: float = 1e-3):
    data = np.load(demos_path)
    obs = torch.as_tensor(data['obs'], dtype=torch.float32)
    actions = torch.as_tensor(data['actions'], dtype=torch.long)
    policy = model.policy
    params = list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    n = len(obs)
    history = []
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n)
        total = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            features = policy.extract_features(obs[idx], policy.pi_features_extractor)
            latent = policy.mlp_extractor.policy_net(features)
            logits = policy.action_net(latent)
            split = torch.split(logits, list(N_VEC), dim=1)
            loss = sum(nn.functional.cross_entropy(split[i], actions[idx, i]) for i in range(len(N_VEC)))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)
        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            history.append({'epoch': epoch, 'loss': round(total / n, 5)})
    print('BC_PRETRAIN', json.dumps(history[-3:]))
    return history


def evaluate(model: PPO, env, episodes: int, seed: int, out_path: Path):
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
            action, _ = model.predict(obs, deterministic=True)
            if oracle > 0:
                total += 1
                correct += int(int(np.asarray(action).reshape(-1)[0]) == oracle)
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
    print('EVAL', json.dumps({k: v for k, v in result.items() if k != 'rows'}))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8912)
    parser.add_argument('--steps', type=int, default=2048)
    parser.add_argument('--out', required=True)
    parser.add_argument('--demos', default='runs/target-a-bc/demos.npz')
    parser.add_argument('--pretrain-epochs', type=int, default=200)
    parser.add_argument('--eval-episodes', type=int, default=20)
    parser.add_argument('--eval-seed', type=int, default=60000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--choice-bonus', type=float, default=0.15)
    parser.add_argument('--ally-penalty', type=float, default=1.0)
    parser.add_argument('--target-masked-penalty', type=float, default=1.0)
    parser.add_argument('--init-policy', default=None)
    parser.add_argument('--checkpoint-every', type=int, default=0)
    parser.add_argument('--reward-mode', choices=('oracle', 'task'), default='oracle')
    parser.add_argument('--target-credit', type=float, default=0.10)
    parser.add_argument('--clear-bonus', type=float, default=5.0)
    parser.add_argument('--n-steps', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--normalize-reward', action='store_true')
    parser.add_argument('--num-envs', type=int, default=1)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def make_env(port):
        base = TargetLockEnv(port=port)
        if args.reward_mode == 'task':
            return TaskOutcomeReward(base, target_credit=args.target_credit, clear_bonus=args.clear_bonus, ally_penalty=args.ally_penalty, target_masked_penalty=args.target_masked_penalty)
        return OracleChoiceReward(base, choice_bonus=args.choice_bonus, ally_penalty=args.ally_penalty, target_masked_penalty=args.target_masked_penalty)

    if args.num_envs > 1:
        vec = SubprocVecEnv([partial(make_env, args.port + i) for i in range(args.num_envs)])
    else:
        vec = DummyVecEnv([partial(make_env, args.port)])
    if args.normalize_reward:
        vec = VecNormalize(vec, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.99)
    if args.init_policy:
        model = PPO.load(args.init_policy, env=vec, device='cpu', verbose=1)
        model.set_env(vec)
        model.learning_rate = 2e-4
        model.ent_coef = 0.01
        history = []
    else:
        model = PPO(
            'MlpPolicy', vec,
            n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=4,
            learning_rate=2e-4, ent_coef=0.01, gamma=0.99,
            policy_kwargs=dict(net_arch=[128, 128]),
            seed=args.seed, verbose=1, device='cpu',
        )
        history = pretrain_policy(model, Path(args.demos), epochs=args.pretrain_epochs)
    (out / 'pretrain.json').write_text(json.dumps(history, indent=2))
    callbacks = []
    if args.checkpoint_every > 0:
        callbacks.append(CheckpointCallback(
            save_freq=args.checkpoint_every,
            save_path=str(out / 'checkpoints'),
            name_prefix='ppo',
        ))
    model.learn(total_timesteps=args.steps, callback=callbacks or None)
    model.save(out / 'policy.zip')
    if isinstance(vec, VecNormalize):
        vec.save(str(out / 'vecnormalize.pkl'))
    eval_env = TargetLockEnv(port=args.port)
    try:
        evaluate(model, eval_env, args.eval_episodes, args.eval_seed, out / 'eval.json')
    finally:
        eval_env.close()
    vec.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
