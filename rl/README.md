# mc-rl — isolated RL for mc-companion

Python 3.10+ / 3.11 package containing two isolated RL tracks for Minecraft Java **1.21.6**:

1. **General NvN Melee Policy (Phase 1–4)**: `RecurrentEntityPointerPolicy` (717-d `obs_v2` / 721-d `selfEquip` ego-centric entity attention + LSTM + pointer target head + 7 action heads + dynamic latent roles / `role_film`) trained over `tools/nvn-bridge.mjs` across 4 isolated server shards (`scripts/nvn_cluster.py`), with frozen milestone assets in [`../artifacts/`](../artifacts/).
2. **Task-oriented Single-Agent RL (`mc-rl-v2`)**: `duel` / `navigate` / `combat` over the authenticated Node RL bridge (`executor/dist/src/rl/server.js`), described in [`../AGENT_REPRODUCTION_SPEC.md`](../AGENT_REPRODUCTION_SPEC.md) and [`../docs/RL_TASKS.md`](../docs/RL_TASKS.md).

Training and offline evaluation never touch the formal companion server (`.server/`). Phase 4 live inference in production `executor/` goes read-only over TCP to `scripts/nvn_live_policy_server.py` with automatic fallback to `mineflayer-pvp`.

---

## Core Modules (`src/mc_rl/`)

### NvN Entity-Pointer & MARL Modules (Active)

| Module | Purpose |
|---|---|
| `entity_pointer.py` | `EntityAttentionEncoder`, `RecurrentEntityPointerPolicy`, `EntityValueNet` (717-d / 721-d `selfEquip`, `num_roles`, `role_film`) |
| `multi_entity.py` / `entity_archetypes.py` / `entity_types.py` | Ego-centric entity token builders, rotation invariance, and 14+ vanilla mob / player archetypes |
| `nvn_multi_env.py` / `nvn_target_env.py` | Variable-N multi-learner (`1v1..4v4` + mixed mob) and 2v2 Gymnasium-style TCP bridge environments |
| `nvn_dual_env.py` / `nvn_league_env.py` | Dual-learner CTDE & league self-play environment wrappers over `tools/nvn-bridge.mjs` |
| `mappo.py` / `opponent_pool.py` | Continuous-sequence BPTT (`build_multi_env_chunks`), symmetric rewards, centralized critic, and EMA-PFSP pool |
| `train_shared_nvn.py` | Phase 3/4 single-weight shared latent-role / `selfEquip` / `role_film` 4-shard trainer |
| `train_mappo_independent.py` | Phase 1/2 independent dual-actor CTDE trainer (`CTDE-Tactical-v1`) |
| `collect_dual_bc.py` / `train_dual_bc.py` / `eval_league_independent.py` | Dual scripted-teacher BC anchor collection, training, and independent evaluation |

### `mc-rl-v2` Task RL Modules

| Module | Purpose |
|---|---|
| `env.py` | Gymnasium client for the Node RL bridge (48-dim obs, `MultiDiscrete([3,3,5,3,2,2,2,2])`, `task=duel|navigate`) |
| `artifacts.py` | Atomic config/health/metrics/JSONL/NPZ/checkpoint writes + fresh-run guards |
| `train.py` | SB3 PPO training, checkpoints, wall-clock truncation, resume, metrics |
| `imitation.py` | `collect` scripted teacher demonstrations; `train` offline BC on the PPO policy container |
| `dagger.py` | DAgger correction: learner-driven rollouts labelled by the scripted teacher + aggregated BC retraining |
| `guard.py` | Deterministic aim+shield guard around a duel policy and a guarded evaluation CLI |
| `evaluate.py` | Independent deterministic PPO/BC evaluation, optional random baseline |
| `smoke.py` | Diagnostics-only scripted/random runs (never learning results) |

> Note: `src/mc_rl/` and `rl/artifacts/` also retain earlier `typed` / `targeting` / `selfplay` / `nbot` experiment scripts and curves at their original module paths so historical reproduction commands and doc notes remain valid.

---

## Common Commands

```bash
# Phase 3/4 NvN evaluation (requires running 4-shard cluster via scripts/nvn_cluster.py)
rl/.venv/bin/python -B scripts/eval_nvn_scale_suite.py \
  --policy artifacts/nvn-equip-kite-v1/policy.pt --preset gear --episodes 50 --out-dir rl/runs/nvn-ego/eval-gear-50

# Phase 4 live inference server (used by executor/ and tools/nvn-live-arena.mjs)
node tools/start-nvn-policy.mjs

# mc-rl-v2 smoke / train / evaluate (requires Node RL bridge on :8890)
python -B -m mc_rl.smoke --base-url http://127.0.0.1:8890 --task navigate --policy scripted --steps 64 --run-dir rl/runs/smoke-nav
python -B -m mc_rl.train --base-url http://127.0.0.1:8890 --task navigate --run-dir rl/runs/ppo-nav --total-timesteps 2048 --walltime-seconds 1800
python -B -m mc_rl.evaluate --task navigate --model rl/runs/ppo-nav/final.zip --run-dir rl/runs/eval-nav --episodes 5
```

Full NvN reproduction recipes are documented in [`../docs/reports/NVN_PHASE3_SHARED_ROLE_AND_EQUIP_REPORT_2026-11-27.md`](../docs/reports/NVN_PHASE3_SHARED_ROLE_AND_EQUIP_REPORT_2026-11-27.md) and [`../docs/reports/NVN_CTDE_TACTICAL_BREAKTHROUGH_2026-11-26.md`](../docs/reports/NVN_CTDE_TACTICAL_BREAKTHROUGH_2026-11-26.md).

## Tests

```bash
cd rl
MPLCONFIGDIR=$PWD/runs/mpl-cache .venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B -m pytest tests/test_nvn_p0_fixes.py -v
```

Tests use `httpx.MockTransport` fake bridges, synthetic obs tensors, and fake Gym environments; no network or Minecraft server is required.
