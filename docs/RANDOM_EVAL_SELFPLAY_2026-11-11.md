# 随机化评估与 self-play 修复（2026-11-11）

## 1. 随机化 warm start 结果

策略：`runs/typed-target-random-1k/policy.zip`（2k best + 1,024 随机化步）

随机评估：每场景 25 局，episode 内随机 1..K 目标、类型、HP 8–20、位置 ±1.5：

| 场景 | 随机 wins |
|---|---:|
| 1v2 zombie（1–2 目标） | **24/25（96%）** |
| 1v2 mixed（1–2 目标） | **22/25（88%）** |
| 2v2 mixed（1–2 目标） | **25/25（100%）** |
| 2v3 mixed（1–3 目标） | **25/25（100%）** |
| **合计** | **96/100（96%）** |

结论：随机化 warm start 在 25 局/场景下成立；1v2 mixed 是最低项（88%）。  
仍不是 50 种子最终结论，下一步可扩到 50。

## 2. self-play 修复进展

已做：

1. `setupArena`：forceload + 地板 + 空气；
2. reset 后重发 `tp` 并校验；
3. `spawnpoint` 设置到 arena，`doImmediateRespawn false`；
4. `scriptedB` 优先用 live entity 查 A，而不是只读 `bot.players[A]`。

结果仍 **0/10**，5 局双方 20 HP。

当前 RCON 位置：

```text
SelfPlayA4: [3997.5, 80, 0.5]
SelfPlayB4: [3992.8, 80, 0.49]
```

A 已经在 arena，不再回世界出生点；但 B 仍向 **x 更小方向**移动，说明 B 的 A 位置缓存仍是旧世界出生点（x≈9.5），不是 A 的 3997。  
所以剩余问题是 **B 的目标位置缓存/目标选择**，不是 A 重生。

## 3. multi-agent bridge

**未实现。** 当前 `multi-mob-bridge` 只控制一个学习 bot；target-head 334 的双策略 selfplay 需要 N-bot bridge。本轮只完成了动态随机化和 selfplay 诊断，没有多智能体训练环境。

## 4. 结论

- 随机化 warm start 初步成立（96/100，25 局/场景）。
- selfplay 仍有 0/10 的 B 目标缓存问题；A 回出生点已修复。
- multi-agent 仍未开始。

## 5. 下一步

1. 修 B 位置缓存：用 RCON/服务器实际 A 坐标更新 B 的目标位置，或用 `lookAt` 到 RCON 坐标。
2. 随机化扩到 50 种子/场景。
3. 实现 2-bot multi-agent bridge（target-lock 8 头），再接 2v2/2v3。
