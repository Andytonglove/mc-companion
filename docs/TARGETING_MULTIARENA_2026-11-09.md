# A：同 server 多 arena 并行采样（2026-11-09）

## 确认

之前的并行确实可以**在同一个 server 里开多个 arena**（`tools/start-arena-pool.mjs` + `SP_ARENA_X=i*1000` 的 selfplay-bridge 做法）。本轮把它移植到了 multi-mob：

- 每个 bridge 有 `MM_ARENA_ID` / `MM_ARENA_X`，arena i 在 `x=i*1000`；
- 目标 tag 用 `mm_a{i}_t{j}`，不回杀其它 arena 的 target；
- 观察里的位置改成 **arena-local**（`x - ARENA_X`），否则 x=1000 的 arena obs 会爆；
- bot/ally 名字按 arena 唯一；
- 新 launcher：`tools/start-multi-mob-pool.mjs`，同一 server 上起 N 个 bridge（base port + i）。

训练侧 `train_target_a_ppo.py` 加 `--num-envs N`，用 `SubprocVecEnv` 同时采样 N 个 arena。

## 实测

同一 `.server-rl2`（25568/25577）上开 2 个 arena（bridge 8912/8913）：

- 4 个玩家（2 bot + 2 ally）同时在线，两个 arena 独立 reset 成功；
- 2 env 训练 2,048 步：**706s（约 11.8 分钟）**；单 env 2,048 步约 1,111s（18.5 分钟），约 **1.57×**；
- 2 个 arena 的 target 独立（tag/坐标分开），互不干扰。

## seed45（2 arena 采样，训练 2,048 步，50 评估种子）

| 训练 seed | 采样 | wins | target acc | targetMasked | 被拒友伤 | mean steps | selfHP |
|---:|---|---:|---:|---:|---:|---:|---:|
| 42 | 1 env | **46/50（92%）** | 93.62% | 12 | **143** | 43.38 | **13.48** |
| 43 | 1 env | 41/50（82%） | **98.50%** | 16 | 91 | 41.2 | 12.44 |
| 44 | 1 env | 45/50（90%） | 94.04% | 21 | 101 | 41.16 | 12.9 |
| **45** | **2 arena** | **47/50（94%）** | 93.52% | **42** | **68** | 43.1 | 12.14 |

## 解读

1. **多 arena 并行可用**：速度约 1.57×，两个 arena 独立，observation/坐标修正后没有明显串扰。
2. **seed45 wins 最高（94%）**，被拒友伤最低（68）；但 **targetMasked 42** 明显更高（选到队友/死目标的步数多），selfHP 12.14 也偏低。
3. 单 seed 不能说明“多 arena 采样更好”：seed42 92%、seed45 94% 的差异在 50 种子下不显著；需要更多训练 seed。
4. **targetMasked 42** 说明 target 头在多 arena/并行采样下更容易选到队友槽；硬 mask 仍然挡住了，但这是下一步要压的指标。
5. 当前 2 arena × 2,048 总步数 = 每个 arena 只 1,024 步；若要和单 env 2,048 公平比较，应该跑 **4,096 总步**（每 arena 2,048）。

## 下一步

1. **seed46/47**：用 2 arena 并行，**4,096 总步**（每 arena 2,048），50 种子评估；看 wins/targetMasked/HP 是否稳定。
2. **4 arena**：`.server-rl2` max-players 20，可开 4 arena（8 bot/ally + targets）；测 4 env 的吞吐和 targetMasked。
3. 若多 arena 的 targetMasked 仍高，加 **targetMasked 步数 penalty** 或对 ally 槽位做更强的 mask/负奖励。
4. 之后再 K=3。
5. B 保持长期目标。

## 产物

- 代码：`tools/multi-mob-bridge.mjs`（arena offset/tag/local obs）、`tools/start-multi-mob-pool.mjs`、`rl/src/mc_rl/train_target_a_ppo.py`（`--num-envs` / SubprocVecEnv）
- 权重/评估：`rl/runs/target-a-multiarena/{policy.zip,eval.json,eval-50b.json,eval-50.json,checkpoints/}`
- server/pool 已关闭。
