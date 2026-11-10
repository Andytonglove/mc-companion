# 混合场景 50 种子复评（2026-11-09）

## 设置

同一批 4 个场景，用 `target-a-mixed-long`（4 env，2k + 续训 2k，共 4,096 步）评估：

| port | 场景 | 目标 | 队友 |
|---:|---|---|---|
| 8912 | 1v2 zombie | zombie+zombie, HP 8/20 | 无 |
| 8913 | 1v2 mixed | zombie+skeleton, HP 8/20 | 无 |
| 8914 | 2v2 mixed | zombie+skeleton, HP 8/20 | 主动脚本 |
| 8915 | 2v3 mixed | zombie+skeleton+spider, HP 8/14/20 | 主动脚本 |

每场景 **50 个种子**（60000–60049），分 15 + 35 两批。

## 结果

| 场景 | wins | target acc | targetMasked | 被拒友伤 | mean steps | selfHP |
|---|---:|---:|---:|---:|---:|---:|
| 1v2 zombie | 43/50（**86%**） | 87.13% | 69 | 0 | 47.48 | 9.02 |
| 1v2 mixed | 39/50（**78%**） | 81.96% | 58 | 0 | 26.72 | 15.60 |
| 2v2 mixed | **50/50（100%）** | **91.56%** | 88 | **261** | 32.70 | 15.48 |
| 2v3 mixed | 41/50（**82%**） | **65.15%** | 41 | 44 | 25.04 | 15.86 |

## 解读

1. **2v2 mixed 是唯一稳定场景**：50/50，target 91.56%；但 targetMasked 88、友伤尝试 261（5.22/局）非常高，硬 gate 仍挡着。
2. **2v3 从 15 种子的 60% 回升到 82%**，但 target 只有 **65.15%**；胜率靠激进打法，不是靠选对目标。
3. **1v2 mixed 78%**，低于 15 种子的 73%–93% 波动区间；target 82%。
4. **1v2 zombie 86%**，target 87%，但 selfHP 9.02 很低，打得很伤。
5. 混合场景确实让策略在多场景都能打，但 **target 质量仍明显低于专用 K=2（94%）**；2v2/2v3 的 targetMasked/友伤尝试偏高，说明 target 头在队友槽上仍不稳。
6. 50 种子下 2v3 不是“崩”，但 65% target 不可接受；需要场景级 BC/课程，而不是继续加 PPO。

## 下一步

1. **按场景重收 BC demos**：1v2 zombie、1v2 mixed、2v2、2v3 各 20–30 局；BC 冷启动后再混合 PPO。
2. **2v3 课程**：先用 3 目标 HP 20/20/20 学选目标，再改 8/14/20；否则 target 头只学会“打最近”。
3. **压 targetMasked/友伤尝试**：2v2 的 261 次尝试需要单独分析；加 masked 步 penalty 或对 ally 槽做更强负奖励。
4. **动态随机化**：bridge reset 接受 `targets/types/healths/positions`，每 episode 抽场景；当前仍是固定 4 bridge。
5. **队友**：脚本队友只是 baseline；真正 2v3 协作需要学习队友/self-play。
6. 保持每场景 50 种子，不再用总平均掩盖 2v3。

## 产物

- `rl/runs/target-a-mixed-long/`（`eval-50b-8912/8913/8914/8915.json` + 15 种子结果）
- 服务端/场景池已关闭。
