# 混合场景 PPO 首轮（2026-11-09）

## 设置

4 个场景在同一个 `.server-rl2` 的 4 个 arena：

| port | 场景 | 目标 | 队友 |
|---:|---|---|---|
| 8912 | 1v2 zombie | zombie+zombie, HP 8/20 | 无 |
| 8913 | 1v2 mixed | zombie+skeleton, HP 8/20 | 无 |
| 8914 | 2v2 mixed | zombie+skeleton, HP 8/20 | 主动脚本 |
| 8915 | 2v3 mixed | zombie+skeleton+spider, HP 8/14/20 | 主动脚本 |

训练：从 K=2 seed42 checkpoint 出发，4 env `SubprocVecEnv`，task outcome，target credit 0.10，先 2,048 步，再续 2,048 步（共 4,096）。每场景只评估 15 种子，**只是首轮诊断，不是最终结论**。

## 首轮 2,048 步

| 场景 | wins | target acc | targetMasked | 被拒友伤 | selfHP |
|---|---:|---:|---:|---:|---:|
| 1v2 zombie | 13/15（86.7%） | 82.47% | 20 | 0 | 11.13 |
| 1v2 mixed | 14/15（93.3%） | 81.51% | 16 | 0 | 18.67 |
| 2v2 mixed | **15/15（100%）** | 87.66% | 20 | 83 | 15.67 |
| 2v3 mixed | 13/15（86.7%） | 67.46% | 6 | 19 | 17.33 |

## 续训到 4,096 步

| 场景 | wins | target acc | targetMasked | 被拒友伤 | selfHP |
|---|---:|---:|---:|---:|---:|
| 1v2 zombie | 14/15（93.3%） | 85.32% | 20 | 0 | 8.87 |
| 1v2 mixed | 11/15（73.3%） | 82.70% | 18 | 0 | 14.67 |
| 2v2 mixed | **15/15（100%）** | **92.06%** | 29 | 81 | 15.33 |
| 2v3 mixed | 9/15（60%） | 61.69% | 10 | 12 | 12.0 |

## 初步解读

1. **2v2 mixed 很稳**：两轮都 15/15，target 87.7→92.1；但友伤尝试 81–83 很高，硬 gate 仍在挡。
2. **1v2 zombie 稳定**：13→14/15，target 82→85，但 selfHP 11.1→8.9，打得更凶。
3. **1v2 mixed 退化**：14→11/15；target 基本不变；15 种子波动大。
4. **2v3 mixed 最弱**：13→9/15，target 67.5→61.7；三目标 + 主动脚本队友仍难；target 头在 3 目标上明显弱。
5. 混合训练确实让策略见到 1v2/2v2/2v3，但 target 质量比专用 K=2（94%）低；这是“泛化 vs 专用”的初步 trade-off。
6. 15 种子不足以定论；2v3 的 60% 需要 50 种子确认。

## 下一步

1. **每场景 50 种子**，先确认 4 个场景的真实胜率/方差；不要再只看总平均。
2. **按场景重收 BC demos**：1v2 zombie、1v2 mixed、2v2、2v3 各 20–30 局；BC 冷启动后再混合 PPO。
3. **2v3 单独加课**：3 目标 HP 20/20/20 先学选目标，再改 8/14/20；必要时加 target 头辅助 loss。
4. **动态随机化**：让 bridge reset 接受 `targets/types/healths/positions`，每 episode 抽场景；当前仍是固定 4 个 bridge。
5. **队友**：脚本主动队友只是 baseline；真正 2v3 协作需要学习队友/self-play。

## 产物

- `rl/runs/target-a-mixed/`（2k，含 `eval.json` + `eval-8913/8914/8915.json`）
- `rl/runs/target-a-mixed-long/`（4k，含同样评估）
- 服务端/场景池已关闭。
