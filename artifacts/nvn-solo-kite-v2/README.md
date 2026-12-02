# NvN Solo-Kite-v2 Frozen Artifacts (2026-12-03)

Frozen checkpoint and **1,600-game (4 suites × 8 × 50-seed)** independent evaluation evidence for the **1818-d 2.5D terrain-aware, food-sustain, equipment-aware, single-weight policy** (`RecurrentEntityPointerPolicy`, `obs_v2=True`, `ego_centric=True`, `num_roles=2`, `role_film=True`, `self_equip_size=12`, `spatial_grid=11`, `spatial_channels=9`).

## Architecture & Lineage

- **Observation (`1818-d`)**: `717-d` ego-centric entity tokens (`7` slots) + `12-d` self-state (`has_shield`, `weapon_tier`, `armor_tier`, `attack_cd`, `obs_f/l/r/b`, `has_food`, `food_level`, `shield_raised`, `recent_damage`) + `9 × 11 × 11` (`1089-d`) ego-centric 2.5D height-slice spatial grid (`floor/feet/head/ceil/hazard` + `enemy_melee/enemy_ranged/enemy_creeper/ally` with perimeter clamping for distant targets).
- **Physical Action Masks**:
  - `shield=1` masked (`-1e4`) whenever `has_shield < 0.5`.
  - `use=1/2` masked (`-1e4`) whenever `has_food < 0.5` or `food_level >= 0.98` (zero gradient on non-food / full-hunger steps).
- **Training Lineage**:
  - Stage 1 (`rl/runs/nvn-ego/solo-kite-v1/policy.pt`): 40,960 steps from `phase4-curr-s2-final`, 12-d `selfEquip`, pack-kiting / anti-surround / creeper retreat / ranged pressure + Stage 1 domain randomization.
  - Stage 2D (`rl/runs/nvn-ego/solo-kite-v2d` → `v2d-final` → `v2d-p2`): 35,840 cumulative spatial steps from `Solo-Kite-v1`, 2.5D `SpatialGridEncoder` (24K params, 5× LR), freshly unlocked `use` head (10× LR + physical mask), KL-anchored to `Solo-Kite-v1` (`--kl-ref`), 31% `2v2` anti-forgetting replay + 69% `1vN` `flat/micro/cave` terrain & low-HP food sustain.

## Files

- `policy.pt`: Single shared checkpoint (`1818-d`, `spatial_grid=11`, `self_equip_size=12`, `role_film=True`).
- `metrics.jsonl`: Final 20-update (10,240-step) Stage 2D-p2 training log.
- `eval-50-terrain-sustain-summary.json`: 400-game fixed-seed (`1800000+`) wilderness micro-terrain, cave, and low-HP food sustain suite (**68.75% = 275/400**).
- `eval-50-solo-pack-summary.json`: 400-game fixed-seed (`1700000+`) outnumbered poor-gear 1vN mob-pack suite (**73.00% = 292/400**; weaponized 350 games = **83.43%**).
- `eval-50-gear-summary.json`: 400-game fixed-seed (`1500000+`) multi-gear anti-forgetting suite (**92.75% = 371/400**; 0.0% shield/use on all 6 unshielded suites).
- `eval-50-scale-summary.json`: 400-game fixed-seed (`1300000+`) 2v2–4v4 multi-agent scale regression (**95.50% = 382/400**, 0 draws, three 50/50 sweeps).
- `SHA256SUMS`: SHA-256 checksums for all frozen files.

## Headline 1,600-Game Evaluation Summary (`--random-sides`)

| Suite (400 games each) | W / L / D | Win Rate | Key Highlights |
|---|---:|---:|---|
| `scale` (2v2–4v4, `1300000+`) | 382 / 18 / 0 | **95.50%** | `2v2_std` 100%, `3v3_std` 100%, `2v2_iron` 100%, `4v4_std` 98% (zero-shot) |
| `gear` (multi-gear, `1500000+`) | 371 / 29 / 0 | **92.75%** | `2v2_sword` 100%, `2v2_def` 100%, `3v3_def` 98%, `2v2_vs_2mob` 92%, unshielded `shield=0.0%` |
| `solo_pack` (1vN mobs, `1700000+`) | 292 / 60 / 48 | **73.00%** | Stone z2 100% (`1.56` dmg), Wood z2 100%, 1v4 Horde 92%, Creeper+Z 94%, Bare 96% survival |
| `terrain_sustain` (`1800000+`) | 275 / 124 / 1 | **68.75%** | `micro_1v2_wood` 100%, `micro_1v3_sword` 84% (+18pp), `cave_1v3_sword` 74% (+18pp), `stone_food_lowhp` 50% (`use=43.6%`) |

## Verify

```bash
cd artifacts/nvn-solo-kite-v2 && shasum -a 256 -c SHA256SUMS
```

## Live Inference

```bash
node tools/start-nvn-policy.mjs
# Default checkpoint: artifacts/nvn-solo-kite-v2/policy.pt on 127.0.0.1:8940
```
