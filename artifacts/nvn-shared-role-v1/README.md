# NvN Shared-Role-v1 Frozen Artifacts (2026-11-27)

Frozen checkpoint and 800-game (16 × 50-seed) full multi-learner evaluation evidence for the **single-weight dynamic latent-role policy** (`RecurrentEntityPointerPolicy`, `obs_v2=True`, `ego_centric=True`, `num_roles=2`, `self_equip_size=0`) trained across `2v2 / 3v3 / 4v4`.

## Files

- `policy.pt`: Single shared checkpoint deployed on every Team-A learner slot (`A1..A4`) with dynamic local-observation latent-role selection (`roles=[0.493, 0.507]`).
- `metrics.jsonl`: 40-update (20,480 env-steps / ~56k agent-steps) 4-shard training log.
- `eval-50-scale-summary.json`: 8 × 50-seed (400 games, `--random-sides`, 0 draws) full multi-learner 2v2/3v3/4v4 + fair-iron + mixed-mob evaluation (**94.50% overall / 95.71% pure PvP**).
- `eval-50-asymmetric-summary.json`: 8 × 50-seed (400 games, `--random-sides`) zero-shot `1v1 / 1v2 / 2v3 / 1v3` outnumbered PvP & mob-pack evaluation.
- `eval-50-pair-baseline-summary.json`: Same 8 × 50-seed scale suite run on the 2-checkpoint `CTDE-Tactical-v1` alternating pair (`a1.pt + a2.pt`, **92.25% overall / 91.71% pure PvP**) for apples-to-apples comparison.

## Headline 50-Seed Scale Suite Results (`--random-sides`, 0/400 draws)

| Suite (50 seeds, full learners) | `CTDE-Tactical-v1` Pair (`a1+a2`) | **Shared-Role-v1 (`policy.pt`)** | Avg Damage (Dealt / Taken) |
|---|---:|---:|---:|
| `2v2_standard_full` (1300000) | 96.0% (48/2/0) | **98.0% (49/1/0)** | 39.50 / 23.66 |
| `3v3_standard_full` (1301000) | 92.0% (46/4/0) | **100.0% (50/0/0)** | 59.82 / 37.20 |
| `4v4_standard_full` (1302000) | 96.0% (48/2/0) | **98.0% (49/1/0)** | 78.90 / 48.00 |
| `2v2_aggressive_heldout_full` (1306000) | 84.0% (42/8/0) | **90.0% (45/5/0)** | 38.64 / 30.70 |
| `3v3_aggressive_heldout_full` (1303000) | 80.0% (40/10/0) | **86.0% (43/7/0)** | 57.88 / 47.06 |
| `2v2_fair_iron_full` (1307000) | 96.0% (48/2/0) | **98.0% (49/1/0)** | 39.35 / 26.01 |
| `4v4_fair_iron_full` (1304000) | 98.0% (49/1/0) | **100.0% (50/0/0)** | 79.69 / 48.99 |
| `3v3_player_2mob_full` (1305000, zero-shot) | **96.0% (48/2/0)** | 86.0% (43/7/0) | 56.66 / 20.24 |
| **Pure PvP 7 Suites (350 games)** | 91.71% (321/29/0) | **95.71% (335/15/0)** | — |
| **All 8 Suites (400 games)** | 92.25% (369/31/0) | **94.50% (378/22/0)** | — |

## Zero-Shot Asymmetric & Outnumbered Suite (`--random-sides`, 400 games)

| Suite (50 seeds, equal gear) | W / L / D | Win Rate | Avg Damage (Dealt / Taken) |
|---|---:|---:|---:|
| `1v1_aggressive_heldout` (1401000) | 50 / 0 / 0 | **100.0%** | 20.00 / 11.04 |
| `1v1_standard_full` (1400000) | 44 / 6 / 0 | **88.0%** | 19.64 / 11.58 |
| `2v3_player_2mob` (1407000) | 44 / 5 / 1 | **88.0%** | 57.81 / 16.34 |
| `2v3_standard_full` (1403000) | 30 / 20 / 0 | **60.0%** | 56.02 / 35.68 |
| `1v2_mobs_zombie_skeleton` (1405000) | 29 / 17 / 4 | **58.0%** | 35.58 / 10.24 |
| `1v3_mobs_pack` (1406000) | 7 / 40 / 3 | 14.0% | 42.13 / 15.80 |
| `1v2_standard_full` (1402000) | 4 / 46 / 0 | 8.0% | 29.82 / 19.56 |
| `1v3_standard_full` (1404000) | 0 / 50 / 0 | 0.0% | 26.90 / 19.70 |

## Verify

```bash
cd artifacts/nvn-shared-role-v1 && shasum -a 256 -c SHA256SUMS
```
