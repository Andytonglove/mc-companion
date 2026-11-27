# NvN Equip-Kite-v1 Frozen Artifacts (2026-11-27)

Frozen checkpoint and 400-game (8 × 50-seed) multi-gear evaluation evidence for the **721-d self-equipment-aware, shield-masked, backpedal-unlocked single-weight policy** (`RecurrentEntityPointerPolicy`, `obs_v2=True`, `ego_centric=True`, `num_roles=2`, `self_equip_size=4`).

## Files

- `policy.pt`: Single shared checkpoint with 4-d self-equipment + attack-cooldown observation (`[has_shield, weapon_tier, armor_tier, attack_cd]`), hard shield action masking when `has_shield == 0`, and unlocked backpedal/spacing exploration (`--unlock-back --kite-coef 0.15`).
- `metrics.jsonl`: 30-update (15,360 env-steps) 4-shard multi-gear training log (`bck: 0.07 -> 0.18~0.22`, `spr: 0.35 -> 0.50`, `roles=[0.494, 0.506]`, 0 draws).
- `eval-50-gear-summary.json`: 8 × 50-seed (400 games, `--random-sides`, 0 draws) multi-gear full multi-learner evaluation (**97.25% overall, 389W / 11L / 0D, four 50/50 sweeps**).

## Headline 50-Seed Multi-Gear Results (`--random-sides`, 0/400 draws)

| Suite (50 seeds, full learners) | Gear | W / L / D | Win Rate | Steps | Avg Damage (Dealt / Taken) | Tactics (`back / strafe / shield / jump / sprint`) |
|---|---|---:|---:|---:|---:|---|
| `1v1_sword_noshield` (1500000) | `sword` (no shield) | 47 / 3 / 0 | **94.0%** | 20.3 | 18.90 / 14.58 | `0.7% / 46.6% / 0.0% / 83.2% / 55.3%` |
| `2v2_sword_noshield` (1501000) | `sword` (no shield) | 50 / 0 / 0 | **100.0%** | 30.5 | 39.92 / 29.56 | `2.3% / 19.0% / 0.0% / 65.7% / 32.3%` |
| `2v2_iron_noshield` (1502000) | `iron_noshield` | 49 / 1 / 0 | **98.0%** | 53.7 | 40.00 / 27.78 | `2.2% / 6.2% / 0.0% / 55.9% / 28.1%` |
| `2v2_bare_noshield` (1503000) | `bare` (bare-handed) | 50 / 0 / 0 | **100.0%** | 161.9 | 39.47 / 28.69 | `5.1% / 11.6% / 0.0% / 92.3% / 32.7%` |
| `1v1_bare_noshield` (1504000) | `bare` (bare-handed) | 50 / 0 / 0 | **100.0%** | 122.7 | 19.51 / 13.48 | `2.5% / 28.4% / 0.0% / 94.4% / 46.5%` |
| `2v2_sword_vs_2mob` (1507000) | `sword` vs zombie+skeleton | 50 / 0 / 0 | **100.0%** | 42.4 | 40.00 / 9.44 | `1.6% / 30.1% / 0.0% / 94.5% / 56.2%` |
| `2v2_default_shielded` (1505000) | `default` (sword+shield) | 47 / 3 / 0 | **94.0%** | 30.6 | 39.78 / 26.82 | `3.2% / 19.3% / 8.1% / 74.8% / 32.8%` |
| `3v3_default_shielded` (1506000) | `default` (sword+shield) | 46 / 4 / 0 | **92.0%** | 33.6 | 59.36 / 44.10 | `3.9% / 9.6% / 1.7% / 75.8% / 26.6%` |
| **All 8 Suites (400 games)** | **Multi-Gear** | **389 / 11 / 0** | **97.25%** | — | — | — |

## Verify

```bash
cd artifacts/nvn-equip-kite-v1 && shasum -a 256 -c SHA256SUMS
```
