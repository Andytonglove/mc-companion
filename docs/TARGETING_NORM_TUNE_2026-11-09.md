# A：normalized checkpoint 曲线 + target credit 0.20（2026-11-09）

## 1. normalized checkpoint 曲线

起点：`target-a-task-norm/policy.zip`（normalized 2048）；20 配对种子 60000–60019。

| normalized checkpoint | wins | target acc | targetMasked | 被拒友伤 | mean steps | selfHP |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 18/20 | 93.01% | 6 | 53 | 43.9 | 12.0 |
| 1536 | 18/20 | 93.19% | 4 | 62 | 42.7 | **13.05** |
| 2048 | **19/20** | **94.96%** | **3** | **40** | 43.35 | 11.5 |

- 2048 仍是 normalized 下 wins/target/友伤最好的点；1536 selfHP 最高但友伤 62；1024 反而 target 最低、友伤 53。
- 归一化后 checkpoint 曲线也没有“越久越好”，和未归一化时一样是波动。

## 2. target credit 0.20（normalized）

从 normalized 2048 继续 2,048 步，`target_credit` 从 0.10 提到 0.20，其余不变：

| 指标 | normalized credit 0.10（基线） | normalized credit 0.20 |
|---|---:|---:|
| wins | **19/20** | 16/20 |
| target acc | **94.96%** | 94.21% |
| targetMasked | **3** | **13** |
| 被拒友伤 | 40 | **22** |
| mean steps | 43.35 | 44.7 |
| selfHP | 11.5 | 12.35 |

- 提高 target credit 没有提升 target acc（94.96→94.21），反而 wins 降到 16/20、targetMasked 升到 13。
- 被拒友伤从 40 降到 22，selfHP 略升；但这更像“打得更保守”，不是“选目标更准”。
- 结论：**单纯加大 target credit 不是优化方向**；它改变了激进程度，但没有改善目标选择。

## 3. 当前候选总结

| 目标 | 推荐 checkpoint | 关键数字 |
|---|---|---|
| 纯 wins | normalized 2048 | 19/20 |
| 均衡/casualty | 未归一化 task-long 2048 | 16/20、target 98.45、masked 0、selfHP 14.35 |
| 友伤最少 | tuned（choice 0.15） | 18/20、target 99.15、友伤 19、selfHP 14.4 |
| 归一化下最均衡 | normalized 2048 | 19/20、target 94.96、友伤 40、selfHP 11.5 |

没有“wins 最高 + target 最高 + 友伤最低”的单点；继续调单一 reward 权重的边际收益已经很低。

## 4. 下一步

1. **先扩评估种子**：对 normalized 2048、未归一化 2048、tuned 做 50–100 种子复评，确认 16–19 的差异不是噪声；这是当前最有价值的一步。
2. **并行环境**：单环境 ~1.4 steps/s 是瓶颈；多 bridge/server 才能做多种子长训练。
3. **K=3**：在评估稳定后扩 3 目标，检验 target 头排序；target credit 保持 0.10，不再加码。
4. 若仍要提升 target 质量，考虑 **学习 target value / 反事实 rollout**，而不是继续扫 oracle 或 credit 权重。
5. B 保持长期目标。

## 产物

- `rl/runs/target-a-task-norm/{eval-1024.json,eval-1536.json,eval.json}`
- `rl/runs/target-a-task-norm-credit20/{policy.zip,eval.json,vecnormalize.pkl,checkpoints/}`
- 服务端/桥已关闭。
