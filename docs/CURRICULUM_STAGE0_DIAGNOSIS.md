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


## 2026-11-09 根因补充：9 头 yaw/pitch 索引错位

Stage 0/2.3 的 autoaim 写的是中位索引（yaw 3 = 0°，pitch 1 = 0°），而 executor 的
9 头战斗动作原来按 `[0,-15,-5,-1,1,5,15]` / `[0,-10,10]`（0 在索引 0）解释。于是：

- 负 yaw 误差（目标在左）时，autoaim 输出 y 0/1/2，executor 实际给 0°/-15°/-5°，
  最大负向误差会变成「不转」；
- 中性 yaw 3 实际是 -1°，中性 pitch 1 实际是 -10°。

现在 executor 的 combat 分支改为 `[-15,-5,-1,0,1,5,15]` / `[-10,0,10]`，
与 `mc_rl.action_bins`、`tools/action-bins.mjs` 一致；旧的 6/8 头 duel/navigation
动作仍保留 spec §10.4 的零在索引 0 布局。Stage 0 的 11/20→0/20 与 gate45 平台
需要在修完索引、1vK obs、命中判定后重跑才能重新归因。
