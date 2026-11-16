# Phase 1：Variable Flat LSTM（2026-11-16）

## 目标

按 `docs/NVN_ROADMAP_TODO_2026-11-16.md`，实现 577 obs / 7 槽 / target 8 的变长 flat LSTM，先过 2v2 gate。

## 实现

- `FlatRecurrentPointerPolicy` 扩展：
  - `obs_size=577`；
  - `target_n=8`；
  - 其余 7 个动作头不变。
- `train_entity_pointer_rnn_bc --flat --obs-size 577 --target-n 8`。
- `eval_entity_pointer --flat --nvn`。
- 新增测试：577 obs / target 8 前向与 act。

## 数据

- 2v2 A=2 B=2，scripted teacher；
- 100 局 / 2,781 样本；
- seed 800000；
- `rl/runs/nvn-phase1/demos-2v2-100.npz`。

## 训练

- 40 epoch；
- val target 93.2%；
- val forward 92.3%；
- val attack 100%。

## 评估

- 2v2 Nvn 环境；
- 50 种子（810000–810049）；
- **42/50（84%）**。

## Gate

```text
Gate 1：2v2 ≥60/100（或 50 种子 ≥30/50）
结果：42/50 → PASS
```

## 注意

- 这是 577 维 Nvn 2v2，和 334 维 2v2 anchor（63%）不是同一环境，不能直接等价比较。
- 84% 只说明 Phase 1 的 2v2 gate 通过，不代表通用 NvN 已经解决。
- 下一步按 roadmap 进入 Phase 2：混合 1v1/1v2 B12/2v2/2v3 B12。

## 产物

- `rl/runs/nvn-phase1/demos-2v2-100.npz`
- `rl/runs/nvn-phase1/flat-bc/rnn_bc.pt`
- `rl/runs/nvn-phase1/flat-bc/eval-50.json`
