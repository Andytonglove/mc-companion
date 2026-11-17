# Phase 2-B：单一 pointer 蒸馏（2026-11-17）

## 目的

以 A（config mixture）为教师，训练一个单一 pointer 共享模型，目标同时覆盖 1v1/1v2/2v2/2v3。

## 数据

从 A 的各 expert 数据中按配置平衡采样，每配置 1,200 样本：

| 配置 | 来源 | 样本 |
|---|---|---:|
| 1v1 | flat teacher | 1,200 |
| 1v2 B12 | pointer expert | 1,200 |
| 2v2 | flat teacher | 1,200 |
| 2v3 B12 | flat teacher | 1,200 |
| 合计 | — | 4,800 |

## 单一 pointer 训练

- entity attention + LSTM + pointer；
- 40 epoch；
- val target **100%**；
- val forward **96.9%**。

## 评估（20 种子，筛查）

| 配置 | 胜 |
|---|---:|
| 1v1 | **20/20（100%）** |
| 1v2 B12 | **1/20（5%）** |
| 2v2 | **19/20（95%）** |
| 2v3 B12 | **19/20（95%）** |

## 低 lr 微调（从 1v2 expert 初始化）

- 初始化：1v2 pointer expert（24/50）；
- 混合 4,800 样本；
- lr 5e-5，10 epoch；
- 1v2 评估：**0/20**。

## 结论

1. 单一 pointer 可以覆盖 1v1/2v2/2v3，且 2v2/2v3 达到 95%。
2. **1v2 在混合训练中崩溃**（1/20）；低 lr 微调也救不回（0/20）。
3. 当前数据/训练配方下，B 的单一共享 pointer **不成立**。
4. A（config mixture）仍是当前唯一三配置都可用的方案。
5. 1v2 的知识在共享训练中被覆盖，和之前的 flat 混合失败一致。

## 下一步

1. **config token / conditional pointer**：把队伍规模/是否有队友作为输入 token，显式条件化；
2. **1v2 adapter**：共享 pointer backbone + 1v2 小 adapter/head；
3. 或者接受 A，不再强求单模型；
4. 2v2/2v3 的 20 种子结果需扩到 50 再作最终结论。

## 产物

- `rl/runs/nvn-phase2/distill-B/demos.npz`：4,800
- `rl/runs/nvn-phase2/distill-B/bc/rnn_bc.pt`：单一 pointer
- `eval-1v1-20.json`：20/20
- `eval-1v2-20.json`：1/20
- `eval-2v2-20.json`：19/20
- `eval-2v3-20.json`：19/20
- `rl/runs/nvn-phase2/distill-B/finetune/`：1v2 0/20
