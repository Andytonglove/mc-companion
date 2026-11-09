"""Scripted A/B probe for multi-mob target selection and friendly-fire masking.

A = TargetLockEnv (target head + full lookAt lock)
B = MicroLockEnv  (target head + direction head + 20-degree micro-lock)

Runs the rule-based oracle through the live multi-mob bridge, then probes the
ally slot to verify that the target mask and attack legality reject friendly
fire.  This is a mechanism/upper-bound experiment, not a learned policy.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mc_rl.multi_mob_modes import MicroLockEnv, TargetLockEnv
from mc_rl.multi_mob_oracle import oracle_action, oracle_slot


def make_env(mode: str, port: int):
    return TargetLockEnv(port=port) if mode == 'a' else MicroLockEnv(port=port)


def bad_ally_action(mode: str, entities) -> np.ndarray:
    ally_slot = 0
    for index, entity in enumerate(entities):
        if entity.get('isAlly'):
            ally_slot = index + 1
            break
    if ally_slot == 0:
        raise RuntimeError('no ally in entity list')
    if mode == 'a':
        return np.asarray([ally_slot, 0, 0, 1, 0, 0, 0, 0], dtype=np.int64)
    return np.asarray([ally_slot, 0, 0, 3, 1, 1, 0, 0, 0, 0], dtype=np.int64)


def run_episode(env, mode: str, seed: int, max_steps: int = 100):
    obs, info = env.reset(seed=seed)
    steps = 0
    ally_damage = 0.0
    target_masked = 0
    reasons = {}
    while steps < max_steps:
        action = oracle_action(env.client.entities, lock=(mode == 'a'))
        obs, reward, done, truncated, info = env.step(action)
        steps += 1
        ally_damage += float(info.get('allyDamage', 0.0) or 0.0)
        target_masked += int(bool(info.get('targetMasked')))
        reason = str(info.get('attackReason', 'none'))
        reasons[reason] = reasons.get(reason, 0) + 1
        if done or truncated:
            break
    alive = int(info.get('alive', -1)) if info else -1
    self_hp = float(info.get('selfHealth', 0.0) or 0.0) if info else 0.0
    return {
        'win': alive == 0 and self_hp > 0,
        'steps': steps,
        'selfHP': self_hp,
        'alive': alive,
        'allyDamage': round(ally_damage, 3),
        'targetMasked': target_masked,
        'allyAttackAttempts': int(info.get('allyAttackAttempts', 0) or 0),
        'attackReasons': reasons,
    }


def run_bad_probe(env, mode: str, seed: int):
    obs, info = env.reset(seed=seed)
    action = bad_ally_action(mode, env.client.entities)
    obs, reward, done, truncated, info = env.step(action)
    return {
        'targetMasked': bool(info.get('targetMasked')),
        'attackReason': info.get('attackReason'),
        'allyDamage': float(info.get('allyDamage', 0.0) or 0.0),
        'selectedEntityId': info.get('selectedEntityId'),
        'allyAttackAttempts': int(info.get('allyAttackAttempts', 0) or 0),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('a', 'b'), required=True)
    parser.add_argument('--port', type=int, default=8911)
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--seed', type=int, default=5000)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    env = make_env(args.mode, args.port)
    rows = []
    try:
        for i in range(args.episodes):
            rows.append(run_episode(env, args.mode, args.seed + i))
        probe = run_bad_probe(env, args.mode, args.seed + 90000)
    finally:
        env.close()
    wins = sum(1 for row in rows if row['win'])
    result = {
        'mode': args.mode,
        'episodes': args.episodes,
        'wins': wins,
        'mean_steps': round(sum(row['steps'] for row in rows) / len(rows), 2),
        'mean_selfHP': round(sum(row['selfHP'] for row in rows) / len(rows), 2),
        'ally_health_loss': round(sum(row['allyDamage'] for row in rows), 3),
        'ally_attack_attempts': sum(int(row.get('allyAttackAttempts', 0) or 0) for row in rows),
        'target_masked': sum(row['targetMasked'] for row in rows),
        'bad_probe': probe,
        'rows': rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
