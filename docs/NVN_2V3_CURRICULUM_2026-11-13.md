# NvN 2v3 课程与 controller 修复（2026-11-13）

## 关键 bug

`nvn-rules.normalizeRoster` 之前忽略 `options.controllers`，teacher-demo 的 `{A1:'scripted'}` 没有生效，A1 实际还是 learner + 零动作。

结果：动态 bridge 的 2v2 teacher 0/10，而 nbot 2v2 teacher 28/50（56%）。修复后：

```text
nvn 2v2 teacher: 5/10
```

与 nbot 的 56% 一致。

## 2v3 平衡诊断

| 配置 | teacher 胜 |
|---|---:|
| 2v2 满血 | 5/10 |
| 2v3 满血 | **0/10** |
| 2v3 B=15 HP | 1/10 |
| 2v3 B=10 HP | **10/10** |

结论：满血 2v3 对 A 队明显不平衡；B=10 是可用的课程起点。

## 2v3 B=10 管线

- demos：20 局 / 428 样本，A1 scripted；
- BC（577 obs，target 8）：val target 93.0%；
- BC 50 种子：**49/50（98%）**；
- BC + pointer PPO 512：**50/50（100%）**。

## 结论

1. 动态 roster + 577 token + pointer + PPO 管线在 2v3 课程上跑通。
2. 但 49/50、50/50 是 **B=10 HP  handicap**，不是满血 2v3。
3. 满血 2v3 teacher 0/10，说明场景不平衡，不能直接宣称 NvN 能力。
4. 2v2 63% 仍是最稳的满血结果。

## 下一步

1. 课程：B=10 → B=15 → B=20，每级 teacher/BC 通过再升级；
2. 若 B=20 teacher 仍 0/10，先改队伍/队友/出生点，而不是继续训练；
3. 3v3 同样先 teacher 基线；
4. 共享策略 selfplay。

## 产物

- `rl/runs/nvn-2v3-b10-bc/bc/entity_pointer_bc.pt`
- `rl/runs/nvn-2v3-b10-ppo/policy.pt`
- `eval-50.json`：49/50、50/50
- 修复：`tools/nvn-rules.mjs` controllers override
