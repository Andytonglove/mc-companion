# NvN Solo-Kite-v3 Frozen Artifacts (2026-12-09)

Frozen checkpoint and **2,400-game (6 × 400-game fixed-seed)** independent evaluation evidence for the **1818-d Phase 5 hazard-terrain-aware, left-right equivariant, single-weight policy** (`RecurrentEntityPointerPolicy`, `obs_v2=True`, `ego_centric=True`, `num_roles=2`, `role_film=True`, `self_equip_size=12`, `spatial_grid=11`, `spatial_channels=9`, `spatial_nav_skip=True`).

## Architecture & Lineage

- **Observation (`1818-d`, zero contract change vs `Solo-Kite-v2`)**: `717-d` ego-centric entity tokens (`7` slots) + `12-d` self-state (`has_shield`, `weapon_tier`, `armor_tier`, `attack_cd`, `obs_f/l/r/b`, `has_food`, `food_level`, `shield_raised`, `recent_damage`) + `9 × 11 × 11` (`1089-d`) ego-centric 2.5D height-slice spatial grid (`floor/feet/head/ceil/hazard` + `enemy_melee/enemy_ranged/enemy_creeper/ally`).
- **Phase 5 `SpatialNavSkip` Equivariant Hazard-Edge Expert (~17K params)**:
  - Pools the `9 × 11 × 11` spatial grid into `13` ego-centric directional sectors (`117-d`, exact left-right paired).
  - Enforces exact **left-right equivariance**: `0.5 * (net(grid) + swap_LR(net(flip_lr(grid))))`, preventing single-side strafe collapse.
  - Gated strictly by `ch4: hazard` inside the `±2`-block (`5 × 5`) local window (`haz_gate ∈ {0, 1}`).
  - Modulates only `fwd/back` (3-way) and `strafe` (3-way) navigation logits while leaving `jump`, `sprint`, `attack`, `shield`, `use`, and all non-hazard states **bit-identical** to `Solo-Kite-v2`.
- **Training Lineage**:
  - Base anchor: `artifacts/nvn-solo-kite-v2/policy.pt` (backbone frozen for mathematical zero forgetting on non-hazard combat).
  - Stage 2a (`rl/runs/nvn-ego/solo-kite-v3c-off`, 15,360 env steps): `--shield-mode off`, `--hazard-shaping`, `--spatial-nav-skip`, `--freeze-backbone-nav`, `--lock-nav-jmp-spr`, training across `cliff`, `riverbank`, and `outpost_slope` with `pillager` crossbow squads.
  - Stage 2b (`rl/runs/nvn-ego/solo-kite-v3c-live`, 10,240 env steps → `ckpt-upd-20`): Shield-in-the-Loop alignment (`--shield-mode live`, `--shield-block-penalty 0.14`) matching `executor/src/rl/nvnPolicyCombat.ts:probeCombatDirectionHazard`.

## Files

- `policy.pt`: Single shared checkpoint (`1818-d`, `spatial_grid=11`, `self_equip_size=12`, `role_film=True`, `spatial_nav_skip=True`).
- `metrics.jsonl`: Final 20-update (10,240-step) Stage 2b (`solo-kite-v3c-live`) training log.
- `eval-50-hazard-terrain-off-summary.json`: 400-game fixed-seed (`1900000+`) hazard terrain suite, pure neural policy `--shield-mode off` (**88.00% = 352/400**, +16.50pp vs v2).
- `eval-50-hazard-terrain-live-summary.json`: 400-game fixed-seed (`1900000+`) hazard terrain suite, live Safe Action Shield `--shield-mode live` (**84.00% = 336/400**, +5.25pp vs v2; `fall_drop=3.00%`, `shield_blk=6.99%`).
- `eval-50-terrain-sustain-summary.json`: 400-game fixed-seed (`1800000+`) micro-terrain, cave & low-HP food sustain suite (**86.50% = 346/400**, +17.75pp vs v2).
- `eval-50-solo-pack-summary.json`: 400-game fixed-seed (`1700000+`) outnumbered poor-gear 1vN mob-pack suite (**83.75% = 335/400**, +10.75pp vs v2; weaponized 350 games = **95.71%**).
- `eval-50-gear-summary.json`: 400-game fixed-seed (`1500000+`) multi-gear anti-forgetting suite (**100.00% = 400/400**, +7.25pp vs v2; 0.0% shield on all 6 unshielded suites).
- `eval-50-scale-summary.json`: 400-game fixed-seed (`1300000+`) 2v2–4v4 multi-agent scale regression (**98.00% = 392/400**, +2.50pp vs v2).
- `SHA256SUMS`: SHA-256 checksums for all frozen files.

## Headline 2,400-Game Evaluation Summary (`--random-sides`)

| Suite (400 games each) | `Solo-Kite-v2` | `Solo-Kite-v3` W / L / D | `Solo-Kite-v3` Win Rate | Key Highlights |
|---|---:|---:|---:|---|
| `hazard_terrain` (`off`, `1900000+`) | 71.50% | 352 / 46 / 2 | **88.00%** (+16.50pp) | `fall_drop` 27.25%→**9.75%** (-64.2%), `water` 6.81%→**0.59%** (-91.3%), `cliff_1v2` 100%, `river_1v2` 100%, `pillager` 98% |
| `hazard_terrain` (`live`, `1900000+`) | 78.75% | 336 / 50 / 14 | **84.00%** (+5.25pp) | `fall_drop` 12.50%→**3.00%** (-76.0%), `water` 1.64%→**0.30%** (-81.7%), `shield_blk` 16.08%→**6.99%** (-56.5%) |
| `terrain_sustain` (`1800000+`) | 68.75% | 346 / 54 / 0 | **86.50%** (+17.75pp) | `micro_1v2_wood` 100%, `micro_1v2_z_sk` 96%, `cave_1v2_z_sk` 96%, `stone_food_lowhp` 82% (`use=39.8%`), non-food `use=0.0%` |
| `solo_pack` (`1700000+`) | 73.00% | 335 / 24 / 41 | **83.75%** (+10.75pp) | Four 50/50 sweeps (`1v2_sword_z_sk`, `stone_z2`, `wood_z2`, `creeper_z`), `1v3_sword` 96%, `1v3_stone` 94%, weaponized **95.71%** |
| `gear` (`1500000+`) | 92.75% | 400 / 0 / 0 | **100.00%** (+7.25pp) | **400/400 undefeated sweep** across all 8 gear matchups; `shield=0.0%` on all 6 unshielded suites |
| `scale` (`1300000+`) | 95.50% | 392 / 8 / 0 | **98.00%** (+2.50pp) | Four 50/50 sweeps (`3v3_std`, `4v4_std`, `3v3_player_2mob`, `2v2_iron`), `4v4_iron` 98% |

## Verify

```bash
cd artifacts/nvn-solo-kite-v3 && shasum -a 256 -c SHA256SUMS
```

## Live Inference

```bash
node tools/start-nvn-policy.mjs
# Default checkpoint: artifacts/nvn-solo-kite-v3/policy.pt on 127.0.0.1:8940
```
