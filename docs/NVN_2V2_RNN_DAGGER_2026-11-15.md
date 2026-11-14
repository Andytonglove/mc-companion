# 2v2 recurrent pointer DAgger（2026-11-15）

## 设置

- 起点：2v2 RNN BC（14/50，28%）；
- DAgger 100 局 / 3,220 样本；
- 合并初始 3,380 → 6,600 样本；
- RNN BC 40 epoch；
- 50 种子评估。

## 结果

- val target **87.5%**；
- val forward **95.3%**；
- val attack **100%**；
- 在线 50 局：**12/50（24%）**。

对比：

| 2v2 策略 | 胜率 |
|---|---:|
| SB3 low-lr BC PPO（best） | **63%** |
| feedforward pointer PPO | 62% |
| RNN BC | 28% |
| **RNN DAgger** | **24%** |

## 结论

1. 2v2 RNN DAgger 没有提升，反而 28% → 24%。
2. 2v2 的 best 仍是 **SB3 63%**；recurrent pointer 在 2v2 不具竞争力。
3. 离线 target 87.5，在线 24%，仍是闭环问题；不是数据量。
4. 不要继续在 2v2 上堆 RNN BC/DAgger。

## 下一步

1. 2v2 保留 63% 模型；
2. 用 63% 模型做 1v2 zero-shot/微调（需适配 334→577）；
3. 或做混合 NvN 训练，而不是单独 2v2 RNN；
4. 2v3 B=12 仍用现有 88%/100% 结果。

## 产物

- `rl/runs/nbot-2v2-rnn/dagger100.npz`：3,220 样本
- `rl/runs/nbot-2v2-rnn/dagger-bc/demos.npz`：6,600 样本
- `rl/runs/nbot-2v2-rnn/dagger-bc/bc/rnn_bc.pt`
- eval-50：12/50
