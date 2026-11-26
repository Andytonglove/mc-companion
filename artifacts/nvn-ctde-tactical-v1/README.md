# NvN CTDE-Tactical-v1 Frozen Artifacts (2026-11-26)

Frozen checkpoints and 50-seed evaluation evidence for the **ego-centric, independent-actor CTDE + unified EMA-PFSP + dual-gate** breakthrough documented in `docs/NVN_CTDE_TACTICAL_BREAKTHROUGH_2026-11-26.md`.

## Files

- `ego-bc-anchor.pt`: 100-episode ego-centric + random-sides dual scripted-teacher BC anchor (`a2_adapter=False`, `ego_centric=True`)
- `a1.pt`: Role-emerged independent actor A1 (`ctde-tactical-20k/best`, update 36; emerged as high-mobility strafing flanker, `strf=81.2%`)
- `a2.pt`: Role-emerged independent actor A2 (`ctde-tactical-20k/best`, update 36; emerged as shield-tank frontline, `shld=65.0%`)
- `gate.json`: Update 36 dual-gate promotion record (`standard 12/12 + anchor 12/12`)
- `eval-50-summary.json`: 8 × 50-seed (400 games, all `--random-sides`, 0 draws) evaluation summary

## Headline 50-Seed Results (`--random-sides`, 0/400 draws)

| Suite (50 seeds each) | W / L / D | Win Rate | Avg Damage (Dealt / Taken) |
|---|---:|---:|---:|
| 2v2 vs `standard` (995000) | 44 / 6 / 0 | **88.0%** | 39.06 / 29.88 |
| 2v2 vs `ego-bc-anchor` (995000) | 39 / 11 / 0 | **78.0%** | 39.02 / 31.54 |
| 2v2 vs held-out `aggressive` (996000) | 37 / 13 / 0 | **74.0%** | 38.34 / 32.56 |
| 2v2 vs held-out `focus` (997000) | 50 / 0 / 0 | **100.0%** | 39.40 / 20.68 |
| 2v2 fair iron (`iron vs iron`, 998000) | 48 / 2 / 0 | **96.0%** | 38.89 / 29.21 |
| 3v3 full 20 HP (1 learner, 999000) | 37 / 13 / 0 | **74.0%** | 56.44 / 50.34 |

## Verify

```bash
cd artifacts/nvn-ctde-tactical-v1 && shasum -a 256 -c SHA256SUMS
```
