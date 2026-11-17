# 课程 PPO 实验（2026-11-17）

## 目的

用 PPO 在不同场景/难度上做课程，尝试提升 1v2 B12。

起点：B 单一 pointer（1v1/2v2/2v3 强，1v2 弱）或 1v2 pointer expert。

## 场景课程

从 B 单一 pointer（`distill-B/bc/rnn_bc.pt`）开始：

| 阶段 | 场景 | 步数 | lr | 评估 |
|---|---|---:|---:|---:|
| 1 | 1v1 | 256 | 3e-5 | **10/10** |
| 2 | 2v2 | 256 | 3e-5 | **8/10** |
| 3 | 1v2 B12 | 256 | 3e-5 | **1/10** |
| 4 | 2v3 B12（从 stage2 分支） | 256 | 3e-5 | **10/10** |

## 1v2 难度课程

从 1v2 pointer expert（48%）开始：

| 阶段 | B HP | 步数 | lr | 评估 |
|---|---|---:|---:|---:|
| 5 | 8 | 256 | 1e-5 | **10/10** |
| 6 | 10 | 256 | 1e-5 | **7/10** |
| 6b | 11 | 256 | 1e-5 | **2/10** |
| 7 | 12 | 256 | 1e-5 | **1/10** |

## 结论

1. PPO 课程能保住 1v1/2v2/2v3：10/10、8/10、10/10。
2. 1v2 在低难度（B8）可以 10/10，但升到 B10 后 7/10，B11 2/10，B12 1/10。
3. **短 PPO 课程不能跨过 B10→B12 的难度台阶**；B12 仍然崩溃。
4. 不是“课程完全无效”：B8/B10 证明课程能逐步建立能力；瓶颈在 B11/B12。
5. 当前 1v2 B12 best 仍是 pointer + DAgger 的 24/50（48%）；PPO 课程没有超过它。

## 下一步

1. 延长 B10 训练步数（2048+），而不是 256；
2. 在 B11 上多停留/多采样，再加到 B12；
3. 用教师/DAgger 在 B11/B12 上补恢复状态；
4. 或接受 A 作为阶段 agent，不再用短 PPO 冲 1v2。

## 产物

- `rl/runs/nvn-curriculum/stage1-1v1/`：10/10
- `rl/runs/nvn-curriculum/stage2-2v2/`：8/10
- `rl/runs/nvn-curriculum/stage3-1v2/`：1/10
- `rl/runs/nvn-curriculum/stage4-2v3/`：10/10
- `rl/runs/nvn-curriculum/stage5-1v2-b8/`：10/10
- `rl/runs/nvn-curriculum/stage6-1v2-b10/`：7/10
- `rl/runs/nvn-curriculum/stage6b-1v2-b11/`：2/10
- `rl/runs/nvn-curriculum/stage7-1v2-b12/`：1/10
