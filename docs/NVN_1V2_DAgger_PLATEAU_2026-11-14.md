# 1v2 DAgger 第二轮回（2026-11-14）

## 方法

- 起点：DAgger100 BC（5/20）；
- 第二轮：20 局 / 480 样本（100 局版本太慢，已终止）；
- 合并：3,587 + 480 = **4,067 样本**；
- BC 120 epoch，forward weight 8。

## 结果

- val target **97.9%**；
- val forward **97.8%**；
- val attack **100%**；
- 在线 20 局：**5/20（25%）**。

## DAgger 曲线

| 轮次 | 数据 | 在线胜 |
|---|---:|---:|
| 初始 BC | 720 | 0/10 |
| DAgger 20 | 1,194 | 1/20（5%） |
| DAgger 100 | 3,587 | 5/20（25%） |
| **DAgger 第二轮 20** | **4,067** | **5/20（25%）** |

## 结论

1. **DAgger 到 25% 后平台化**：第二轮没有提升。
2. 离线 target/forward 已 97.9/97.8，在线仍 25% → 单步 BC 上限。
3. 1v2 仍未修复；继续加 DAgger 轮数收益很低。
4. 2v2 63% 仍是当前最稳结果；满血 1v2/2v3 都不可用。

## 下一步

1. 停止 DAgger 堆数据；
2. 1v2 改动作序列模型或 PPO 微调（用 25% 策略作 init）；
3. 或者把 1v2 明确列为“不支持”，只保留 1v1/2v2/2v3 B12；
4. 通用 NvN 需要先解决队伍平衡，而不是单场景 BC。

## 产物

- `rl/runs/nvn-1v2-b12-bc/dagger20b.npz`：480 样本
- `rl/runs/nvn-1v2-b12-bc/dagger120-bc/demos.npz`：4,067 样本
- `rl/runs/nvn-1v2-b12-bc/dagger120-bc/bc/entity_pointer_bc.pt`
- eval-20：5/20
