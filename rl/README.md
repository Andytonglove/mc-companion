# mc-rl — isolated RL for mc-companion

Python 3.10+ / 3.11 package implementing the client + training half of the
isolated Minecraft 1.21.6 task-oriented RL environment (`mc-rl-v2`: `duel` +
`navigate`) described in `AGENT_REPRODUCTION_SPEC.md` (sections 10, 11, 12-J,
13.4/13.5, 14.4) and `docs/RL_TASKS.md`.

This package **never** drives the live game directly: every environment
interaction goes through the authenticated Node RL bridge (`mc-rl-v2`)
bound to loopback. Training/evaluation never touch the production server or
the production executor.

## Modules

| module | purpose |
|---|---|
| `mc_rl.env` | Gymnasium client for the Node RL bridge (48-dim obs, `MultiDiscrete([3,3,5,3,2,2,2,2])`, `task=duel|navigate`) |
| `mc_rl.artifacts` | atomic config/health/metrics/JSONL/NPZ/checkpoint writes + fresh-run guards |
| `mc_rl.train` | SB3 PPO training, checkpoints, wall-clock truncation, resume, metrics |
| `mc_rl.imitation` | `collect` scripted teacher demonstrations; `train` offline BC on the PPO policy container |
| `mc_rl.dagger` | DAgger correction: learner-driven rollouts labelled by the scripted teacher + aggregated BC retraining |
| `mc_rl.guard` | Deterministic aim+shield guard around a duel policy and a guarded evaluation CLI |
| `mc_rl.evaluate` | independent deterministic PPO/BC evaluation, optional random baseline |
| `mc_rl.smoke` | diagnostics-only scripted/random runs (never learning results) |

## Usage

```bash
python -B -m mc_rl.smoke --base-url http://127.0.0.1:8890 --task navigate --policy scripted --steps 64 --run-dir rl/runs/smoke-nav
python -B -m mc_rl.train --base-url http://127.0.0.1:8890 --task navigate --run-dir rl/runs/ppo-nav --total-timesteps 2048 --walltime-seconds 1800
python -B -m mc_rl.evaluate --task navigate --model rl/runs/ppo-nav/final.zip --run-dir rl/runs/eval-nav --episodes 5
python -B -m mc_rl.imitation collect --base-url http://127.0.0.1:8890 --task navigate --run-dir rl/runs/demos-nav --episodes 40 --max-steps 80 --seed 3000
python -B -m mc_rl.imitation train --dataset rl/runs/demos-nav/demonstrations.npz --run-dir rl/runs/bc-nav
python -B -m mc_rl.dagger --dataset rl/runs/demos-duel/demonstrations.npz \
  --model rl/runs/bc-duel/bc_policy.zip --run-dir rl/runs/dagger-duel \
  --task duel --stage stationary --rounds 2 --episodes-per-round 30 --max-steps 40
```

## Tests

```bash
cd rl && MPLCONFIGDIR=$PWD/runs/mpl-cache .venv/bin/python -B -m unittest discover -s tests -v
```

Tests use `httpx.MockTransport` fake bridges and fake Gym environments; no
network or Minecraft server is required.
