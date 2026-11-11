# 随机化 warm start 与 self-play 修复尝试（2026-11-11）

## 1. 随机化 warm start

从 2k best `ppo_2048_steps.zip` 继续 1,024 步：

- `--randomize`，4 env，reward scale 0.2；
- 训练完成：`rl/runs/typed-target-random-1k/policy.zip`；
- 固定场景 8912 评估 10 局：**9/10**；
- 尚未做随机场景 50 种子评估，不能把 9/10 当成随机化泛化结论。

## 2. self-play bridge 修复尝试

已修改 `tools/selfplay-bridge.mjs`：

- 增加 `setupArena`：forceload + 地板 + 空气；
- reset 后重新 teleport 并校验 A/B 是否在 arena；
- 启动参数 `SP_ARENA_X=4000`，独立 arena。

结果仍然 **0/10**，5 局双方 20 HP。

RCON 位置：

```text
SelfPlayA4: [9.5, 80, 10.5]     # 世界出生点附近
SelfPlayB4: [3993.2, 80, 0.49]  # x=4000 arena
```

A 不在自己的 arena，说明 **A 被重置/重生死回世界出生点**，而不是简单的“B 不攻击”。下一次要查：

1. A 是否在 reset 后死亡（掉虚空/被方块卡死）；
2. `doImmediateRespawn` 与 world spawn 的关系；
3. teleport 是否在 A 的 chunk 加载前执行；
4. 是否需要在 arena 设置 `spawnpoint` 并禁止世界出生点回传。

## 3. multi-agent bridge

**未实现。** 当前 `multi-mob-bridge` 只控制一个学习 bot，不能给两个 policy bot 同时发 8 头 target-lock action。需要新 bridge：

```text
N bots (2..5)
每 tick 收 N 个 action
返回 N 份 obs/reward/done
```

这不是改一个 env 参数能完成的。

## 4. 结论

- 随机化 warm start 已跑，但只做了固定场景 10 局，**不能宣称随机化泛化**。
- selfplay 0/10 的根因进一步定位到 **A 回世界出生点**，不是策略；但尚未修好。
- multi-agent bridge 未开始，当前没有可用的 2v2/2v3 self-play 训练环境。

## 5. 下一步

1. 修 selfplay A 重生/传送：设置 arena `spawnpoint`，reset 后强制 `tp` 并校验，必要时禁用 immediate respawn。
2. 随机场景 50 种子评估 warm-start policy。
3. 实现 multi-agent bridge（2 bots 起步），再接 2v2/2v3。
4. 保持 2k best 为基线；target acc 不参与选模。
