# Curriculum Stage 0 诊断（2026-11-08）

## 结果

```text
初始 Stage 0: 11/20  (deterministic 6/10, stochastic 6/10)
续训 8k:      0/20, target 多数 20 HP
```

## 强制动作 probe

固定 `forward=1, attack=1`，autoaim：

```text
seed 500001: target 8 HP → 34 步击杀，kill=true
seed 500002: target 1 HP，100 步未击杀，reason=null
```

bridge 日志：

```text
rl: invalid attack ... reason=yaw_error
rl: invalid attack ... reason=pitch_error
```

说明：

- 环境、攻击、kill 本身可用；
- 但 autoaim 的 7/5 档角度控制会在近距离/移动目标上反复错过 `attackLegality` 的 yaw/pitch 容差；
- forward+attack 不会自己“贴住并补刀”。

## 另一个 bug（已修）

Stage 0 eval 曾出现：

```text
targetHealth = 0
win = False
```

controller 修复：targetDead + 玩家存活 → killConfirmed=true（提交 235f027）。

## 结论

```text
1. 初始策略能打到 11/20，不是完全不会
2. 续训 8k 后策略塌陷到 0/20
3. 强制动作也补不到最后一刀，根因是攻击合法性/autoaim 精度
4. 不能继续盲目加训练步数
```

## 下一步

1. 修 autoaim：用更细角度或直接 `lookAt` 执行层；
2. action probe 通过后再训练；
3. 加 early stop / checkpoint 回滚；
4. 每阶段独立评估，不达标不升级。
