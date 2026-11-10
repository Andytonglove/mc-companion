# A：并行环境 + 训练 seed 重复（2026-11-09）

## 并行环境

利用已有的隔离服目录：

- A：`.server-rl`，端口 **25567/25576**；bridge `8912`；bot `MultiMob0` + ally `MultiMobAlly0`
- B：`.server-rl2`，端口 **25568/25577**；bridge `8913`；bot `MultiMob1` + ally `MultiMobAlly1`

两个训练进程、两个评估进程可以同时跑；每个环境独立 reset/step，互不干扰。

实测：

- 两个 2,048 步训练并行：约 **21 分钟** 完成两个（串行约 38 分钟，约 1.8×）；
- 两个 25 局评估并行：约 **7–8 分钟**（串行约 16–20 分钟，约 2×）。

## 训练 seed 重复（同一配置，2,048 步）

配置：BC 200 epochs 冷启动 → task outcome PPO，target credit 0.10、clear bonus 5、无 oracle reward、无 normalization、`n_steps=512`、`batch=128`。

评估：同一组 **50 个种子（60000–60049）**，每个 seed 分两批 25 局、两批并行跑。

| 训练 seed | wins | target acc | targetMasked | 被拒友伤 | mean steps | selfHP |
|---:|---:|---:|---:|---:|---:|---:|
| 42（已有） | **46/50（92%）** | 93.62% | 12 | **143** | 43.38 | **13.48** |
| 43 | 41/50（82%） | **98.50%** | 16 | 91 | 41.2 | 12.44 |
| 44 | 45/50（90%） | 94.04% | 21 | 101 | 41.16 | 12.9 |

## 解读

1. **训练 seed 方差很大**：同一配置，wins 从 **82% 到 92%**，均值约 88%；seed 42 的 92% 不能代表这个配置。
2. **target acc 与 wins 不相关**：seed43 target 最高（98.5%）但 wins 最低（82%）；seed44 target 94.0% 却有 90%。
3. **友伤尝试/HP 也随 seed 波动**：seed42 友伤 143 最高、HP 13.48；seed43 友伤 91、HP 12.44；seed44 友伤 101、HP 12.9。
4. 并行环境可用：2 个训练/评估进程同时跑，速度约 1.8–2×；之前 20/50/100 种子的结论仍成立，但**单次训练不能代表配置**。

## 当前结论

- 这个配置的胜率大致在 **82–92%（50 种子）**，不是稳定的 91%。
- 需要 **3–5 个训练 seed** 才能给配置级结论；单个 seed 的 checkpoint 只能算一个样本。
- target acc、友伤、HP 都不能单独代表“更好”；seed42/43/44 各有不同 trade-off。

## 下一步

1. **加 seed 45/46**：用并行环境再跑两个训练 seed，凑到 5 个；每个 50 种子评估，报均值 ± 范围。
2. **保持并行**：训练和评估都走双环境；后续 K=3 也至少双环境。
3. **配置级选择**：如果 5 个 seed 的均值仍没有明显差异，就不再用单一 reward 权重继续调，转 K=3/并行更多环境。
4. B 保持长期目标。

## 产物

- `rl/runs/target-a-seed43/{policy.zip,eval.json,eval-50b.json,eval-50.json,checkpoints/}`
- `rl/runs/target-a-seed44/{policy.zip,eval.json,eval-50b.json,eval-50.json,checkpoints/}`
- 对照 seed42：`rl/runs/target-a-task-long/eval-50.json`
- 两个 server/bridge 已关闭。
