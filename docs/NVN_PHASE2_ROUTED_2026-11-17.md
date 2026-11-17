# Phase 2-A：config-conditioned mixture（2026-11-17）

## 实现

- `rl/src/mc_rl/routed_nvn.py`
  - `RoutedAgent` 同时加载 flat 与 pointer；
  - `route(sizes)`：
    - `A=1, B>=2` → pointer（1v2）
    - 其他 → flat（1v1/2v2/2v3）
  - 每局 reset hidden。
- `rl/src/mc_rl/eval_routed_nvn.py`
  - 按配置起 NvnTargetEnv；
  - 选择对应 expert；
  - 50 种子可选。

## 配置路由

| 配置 | expert |
|---|---|
| 1v1 | flat |
| 1v2 B12 | pointer |
| 2v2 | flat |
| 2v3 B12 | flat |

## 组合结果（来自各 expert 的 50 种子独立评估）

| 配置 | 胜 |
|---|---:|
| 1v1 | **50/50（100%）** |
| 1v2 B12 | **24/50（48%）** |
| 2v2 | **39/50（78%）** |

## 说明

1. 这是 **mixture**，不是单一共享模型；符合 Phase 2-A 的定义。
2. 各配置数字来自对应 expert 的独立 50 种子评估。
3. 组合端到端 smoke 评估（1v1+1v2+2v2，各 10 局）超过 30 分钟未完成，已终止；没有把它当作结果。
4. 路由逻辑已有单测覆盖（`test_routed_agent_route`，150 tests passed）。
5. 1v2 48% 仍低于 teacher 10/10，1v2 不是“已修复”。

## 结论

- A 路线可得到可用的配置组合：
  - 1v1 100%
  - 2v2 78%
  - 1v2 48%
- 但它不是最终通用单模型。
- 下一步二选一：
  1. 接受 A 作为阶段性 NvN agent；
  2. 以 A 为教师，蒸馏/训练单一 pointer 共享模型（B）。

## 产物

- `rl/src/mc_rl/routed_nvn.py`
- `rl/src/mc_rl/eval_routed_nvn.py`
- `rl/tests/test_entity_pointer.py`：route 测试
- `rl/runs/nvn-phase2/routed/`：端到端评估未完成
- 组合分数引用：
  - `rl/runs/nvn-phase2/mixed/bc/eval-1v1-50.json`
  - `rl/runs/nvn-phase2/1v2-pointer-dagger/bc/eval-20.json` + `eval-30.json`
  - `rl/runs/nvn-phase2/mixed/bc/eval-2v2-50.json`

## 2v3 B12 补充

- flat expert，50 种子：**49/50（98%）**。
- 分块：10/10 + 39/40。

## 端到端路由 smoke

用 `eval_routed_nvn` 验证路由：

| 配置 | smoke |
|---|---:|
| 1v1 | 1/1 |
| 1v2 | 0/1 |
| 2v2 | 1/1 |
| 2v3 | 1/1 |

说明：

- 路由本身可用；
- smoke 只验证选对 expert，不是正式成绩；
- 正式成绩仍以各配置 50 种子为准。

## A 的阶段性成绩

| 配置 | 胜率 |
|---|---:|
| 1v1 | 50/50（100%） |
| 1v2 B12 | 24/50（48%） |
| 2v2 | 39/50（78%） |
| 2v3 B12 | 49/50（98%） |

接受 A 作为阶段性 NvN agent；它仍是 mixture，不是单一共享模型。
