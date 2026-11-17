# 通用 pointer 从零课程：首轮结果（2026-11-17）

## 设置

- 架构：`RecurrentEntityPointerPolicy`（entity attention + LSTM + pointer，577/7/target 8）；
- 初始化：`scratch_1v1_passive` 随机初始化，后续阶段 warm-start 自己的权重；
- 不使用 teacher/BC/DAgger；
- 每阶段短评估，不是最终 50 种子。

## 结果

| 阶段 | 训练步数 | 评估 | 备注 |
|---|---:|---:|---|
| 1v1 passive | 2048 | **20/20** | 随机初始化 |
| 1v1 standard | 512 | **4/5（80%）** | 从 passive 升级 |
| 1v2 B8 | 1024 | **5/5** | chase/none/4.5 |
| 1v2 B10 | 1024 | **5/5** | standard/leather/4.0 |
| 1v2 B12 | 1024 | **8/10（80%）** | standard/default/3.5 |

## 结论

1. **同一 pointer 架构、无 teacher**，可以走完：
   ```text
   1v1 passive -> 1v1 standard -> 1v2 B8 -> B10 -> B12
   ```
2. 1v2 B12 达到 **8/10**，说明“从零课程 + 通用 pointer 架构”在这条链上是可行的初证。
3. 这是 5–20 局筛查，不是 50 种子；不能当最终成绩。
4. 2v2 阶段尝试时 RCON/环境卡住，未完成，不能声称 2v2 已通过。
5. 与 A mixture（1v2 48%）相比，这条从零链的 B12 评估更高，但样本量小，需 50 种子确认。

## 注意事项

- `1v1 standard` 4/5 只过 70% gate 边缘；
- `1v2 B12` 8/10 若 50 种子掉到 40% 以下，仍算失败；
- 2v2/2v3 是通用模型必须补的，不然只是 1v1/1v2 专用；
- RCON timeout 是环境问题，不是模型失败。

## 下一步

1. 用 **50 种子**重评 1v1 standard、1v2 B12；
2. 补 2v2、2v3 B12；
3. 若 2v2/2v3 掉点，说明“从零链”过拟合 1v2，需要 replay/混合采样；
4. 若 50 种子仍稳定，则这是单架构通用 NvN 的第一条可行证据。

## 产物

- `rl/runs/nvn-general-pointer/1v1-standard-512/`
- `rl/runs/nvn-general-pointer/1v2-b8/`
- `rl/runs/nvn-general-pointer/1v2-b10/`
- `rl/runs/nvn-general-pointer/1v2-b12/`
- 2v2：`rl/runs/nvn-general-pointer/2v2/`（未完成）
