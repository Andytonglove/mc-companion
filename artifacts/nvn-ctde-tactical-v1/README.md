# NvN CTDE-Tactical-v1 Frozen Artifacts (2026-11-26)

Frozen checkpoints and 50-seed evaluation evidence for the **ego-centric, independent-actor CTDE + unified EMA-PFSP + dual-gate** breakthrough documented in `docs/reports/NVN_CTDE_TACTICAL_BREAKTHROUGH_2026-11-26.md`.

## Files

- `ego-bc-anchor.pt`: 100-episode ego-centric + random-sides dual scripted-teacher BC anchor (`a2_adapter=False`, `ego_centric=True`)
- `a1.pt`: Role-emerged independent actor A1 (`ctde-tactical-20k/best`, update 36; emerged as high-mobility strafing flanker, `strf=81.2%`)
- `a2.pt`: Role-emerged independent actor A2 (`ctde-tactical-20k/best`, update 36; emerged as shield-tank frontline, `shld=65.0%`)
- `gate.json`: Update 36 dual-gate promotion record (`standard 12/12 + anchor 12/12`)
- `eval-50-summary.json`: 8 × 50-seed (400 games, all `--random-sides`, 0 draws) pure-player evaluation summary
- `eval-mixed-mob-50-summary.json`: 8 × 50-seed (400 games, all `--random-sides`, 0 draws) multi-learner (`A1+A2`) zero-shot mob & player+mob evaluation summary

## Headline 50-Seed Results (`--random-sides`, 0 draws)

### Pure Player NvN (400 games)

| Suite (50 seeds each) | W / L / D | Win Rate | Avg Damage (Dealt / Taken) |
|---|---:|---:|---:|
| 2v2 vs `standard` (995000) | 44 / 6 / 0 | **88.0%** | 39.06 / 29.88 |
| 2v2 vs `ego-bc-anchor` (995000) | 39 / 11 / 0 | **78.0%** | 39.02 / 31.54 |
| 2v2 vs held-out `aggressive` (996000) | 37 / 13 / 0 | **74.0%** | 38.34 / 32.56 |
| 2v2 vs held-out `focus` (997000) | 50 / 0 / 0 | **100.0%** | 39.40 / 20.68 |
| 2v2 fair iron (`iron vs iron`, 998000) | 48 / 2 / 0 | **96.0%** | 38.89 / 29.21 |
| 3v3 full 20 HP (1 learner, 999000) | 37 / 13 / 0 | **74.0%** | 56.44 / 50.34 |

### Multi-Learner (`A1+A2`) Zero-Shot Mob & Player+Mob (400 games, 93.5% overall)

| Suite (50 seeds each) | W / L / D | Win Rate | Avg Damage (Dealt / Taken) |
|---|---:|---:|---:|
| 2v2 vs `2 zombie` (1200000) | 50 / 0 / 0 | **100.0%** | 40.00 / 12.82 |
| 2v2 vs `zombie + skeleton` (1201000) | 50 / 0 / 0 | **100.0%** | 40.00 / 9.40 |
| 2v2 vs `zombie + spider` (1207000) | 50 / 0 / 0 | **100.0%** | 36.00 / 8.60 |
| 2v2 vs `player + zombie` (1203000) | 50 / 0 / 0 | **100.0%** | 38.88 / 21.36 |
| 2v2 vs `player + skeleton` (1204000) | 49 / 1 / 0 | **98.0%** | 39.48 / 20.76 |
| 2v3 vs `player + zombie + skeleton` (1205000) | 46 / 4 / 0 | **92.0%** | 58.00 / 24.86 |
| 2v2 vs `zombie + creeper` (1202000) | 43 / 7 / 0 | **86.0%** | 38.68 / 27.15 |
| 2v3 vs `2 player + zombie` (1206000) | 36 / 14 / 0 | **72.0%** | 55.00 / 32.06 |

## Verify

```bash
cd artifacts/nvn-ctde-tactical-v1 && shasum -a 256 -c SHA256SUMS
```
