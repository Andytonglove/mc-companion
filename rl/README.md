# mc-rl — isolated RL for mc-companion

Python 3.10+ / 3.11 package implementing the client + training half of the
isolated Minecraft 1.21.6 combat RL environment described in
`AGENT_REPRODUCTION_SPEC.md` (sections 10, 11, 12-J, 13.4/13.5, 14.4).

This package **never** drives the live game directly: every environment
interaction goes through the authenticated Node RL bridge (`mc-rl-v1`)
bound to loopback. Training/evaluation never touch the production server or
the production executor.

## Modules

| module | purpose |
|---|---|
| `mc_rl.env` | Gymnasium client for the Node RL bridge (32-dim obs, `MultiDiscrete([3,3,5,3,2,2])`) |
| `mc_rl.artifacts` | atomic config/health/metrics/JSONL/NPZ/checkpoint writes + fresh-run guards |
| `mc_rl.train` | SB3 PPO training, checkpoints, wall-clock truncation, resume, metrics |
| `mc_rl.imitation` | `collect` scripted teacher demonstrations; `train` offline BC on the PPO policy container |
| `mc_rl.evaluate` | independent deterministic PPO/BC evaluation, optional random baseline |
| `mc_rl.smoke` | diagnostics-only scripted/random runs (never learning results) |

## Usage

```bash
python -B -m mc_rl.smoke --base-url http://127.0.0.1:8890 --policy scripted --steps 128 --run-dir rl/runs/smoke-new
python -B -m mc_rl.train --base-url http://127.0.0.1:8890 --run-dir rl/runs/ppo-new --total-timesteps 4096 --walltime-seconds 1800
python -B -m mc_rl.evaluate --model rl/runs/ppo-new/final.zip --run-dir rl/runs/eval-new --episodes 3 --random-baseline
python -B -m mc_rl.imitation collect --base-url http://127.0.0.1:8890 --run-dir rl/runs/demos-new --episodes 48 --max-steps 80 --seed 2000
python -B -m mc_rl.imitation train --dataset rl/runs/demos-new/demonstrations.npz --run-dir rl/runs/bc-new
```

## Tests

```bash
cd rl && MPLCONFIGDIR=$PWD/runs/mpl-cache .venv/bin/python -B -m unittest discover -s tests -v
```

Tests use `httpx.MockTransport` fake bridges and fake Gym environments; no
network or Minecraft server is required.
