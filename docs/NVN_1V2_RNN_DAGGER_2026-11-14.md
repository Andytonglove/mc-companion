# Recurrent pointer DAgger（2026-11-14）

## 1. RNN BC 种子方差

同一 RNN BC：

| 种子块 | 胜 |
|---|---:|
| 640000–640019 | 8/20（40%） |
| 670000–670019 | 0/20（0%） |

20 局块之间差异极大，不能单块下结论。

## 2. RNN DAgger 20

- 起点：RNN BC（8/20 块）；
- RNN DAgger 20 局 / 481 样本；
- 合并 4,548 样本；
- RNN BC 30 epoch；
- val target 96.9%、forward 96.7%、attack 100%；
- 在线 20 局：**0/20**。

## 结论

1. RNN BC 的 8/20 不能确认；换种子块就是 0/20。
2. RNN DAgger 20 没有带来提升，反而 0/20。
3. 1v2 仍未修复；需要 50/100 种子才能判断 RNN 是否真的优于 feedforward。
4. 不能把 8/20 当最终结果。

## 下一步

1. RNN BC 与 feedforward BC 各跑 50/100 独立种子，比较；
2. RNN DAgger 用 100+ 局，且分块评估；
3. 2v2 63% 仍最稳。

## 产物

- `rl/runs/nvn-1v2-b12-rnn-bc/dagger20.npz`：481 样本
- `rl/runs/nvn-1v2-b12-rnn-bc/dagger20-bc/bc/rnn_bc.pt`
- eval-20：0/20
- prev eval-20：8/20
