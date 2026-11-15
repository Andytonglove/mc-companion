# 2v2 对照实验：为什么 pointer 训不出来（2026-11-15）

## 对照设计

同一 2v2 数据（100 局 / 3,380 样本）、同一环境，改模型/训练：

| 对照 | 模型 | 训练 | 50 种子 |
|---|---|---|---:|
| A | 展平 334 + MLP + LSTM + 5-way target | SB3 RecurrentPPO BC | **30/50（60%）** |
| B | entity attention + LSTM + pointer | 自定义 BC + 自定义 PPO | 15/50（30%） |
| C | 展平 334 + MLP + LSTM + 5-way target | 自定义 BC（hidden 每步 detach） | 9/50（18%） |
| C-fix | 同上 | 自定义 BC + 真正 BPTT | 20/50（40%） |
| pointer-fix | attention + LSTM + pointer | 自定义 BC + 真正 BPTT | 13/50（26%） |

## 关键发现

### 1. 数据/teacher 不是瓶颈

对照 A 用同一数据、同一 334 环境，SB3 BC 直接 **60%**。  
所以 2v2 示范数据足够，问题在训练/模型。

### 2. 自定义 BC 实现是主因

同一个 flat 架构：

```text
SB3 BC:        60%
自定义 BC:     18%
自定义 BC+BPTT: 40%
```

之前的自定义 BC 每步 `hidden.detach()`，LSTM 实际上**没有跨时间反传**，只学到单步映射。  
改成真正 BPTT 后 18% → 40%，但仍比 SB3 BC 低 20 点。

### 3. attention/pointer 额外掉点

同一自定义 BC + BPTT：

```text
flat + 5-way target: 40%
attention + pointer: 26%
```

说明在 2v2 固定 4 槽任务上：

- attention 收益低；
- pointer target 的 token 化没有带来收益；
- 动作头只看 pooled embedding，可能丢失 slot 细节；
- 额外参数/优化难度反而掉分。

### 4. 63% 模型不是“结构神秘”

它就是 flat 334 + MLP + LSTM + 5-way target，  
用 SB3 RecurrentPPO BC + 低 lr PPO 训出来的。

## 结论

1. **2v2 pointer 训不出来，主因是自定义 BC 训练实现，不是 pointer 思想。**
2. 修 BPTT 有帮助（18→40），但仍不如 SB3 BC（60）。
3. **attention/pointer 在固定 4 槽 2v2 上没有优势**，反而掉点（40→26）。
4. 2v2 best 仍是 SB3 63%；不要用当前 pointer 替换。
5. 如果要做 pointer，先解决训练管线，而不是继续加数据/PPO。

## 下一步

1. 保留 flat 63% 模型作为 2v2 baseline；
2. pointer 训练改成与 SB3 RecurrentPPO 等价（真正的序列 buffer/BPTT/优化器配置）；
3. 2v2 固定 4 槽先不做 attention，等 3v3/4v4；
4. 1v2 的 RNN 42% 也需要用修正后的 BC 重测。

## 产物

- A：`rl/runs/nbot-2v2-rnn/controlA/rnn_bc.zip`（30/50）
- B：`rl/runs/nbot-2v2-rnn/controlB/policy.pt`（15/50）
- C：`rl/runs/nbot-2v2-rnn/controlC/rnn_bc.pt`（9/50）
- C-fix：`rl/runs/nbot-2v2-rnn/controlC-bptt/rnn_bc.pt`（20/50）
- pointer-fix：`rl/runs/nbot-2v2-rnn/pointer-bptt/rnn_bc.pt`（13/50）
