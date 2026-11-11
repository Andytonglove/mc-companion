# self-play RCON 目标修复（2026-11-11）

## 问题

之前 `SelfPlayA4/B4` 0/10、双方 20 HP：

- A 已回到 arena（spawnpoint 修复）；
- B 仍向 `-x` 移动，追的是世界出生点 x≈9.5 的旧 A 坐标；
- 说明 B 的 mineflayer 玩家实体位置缓存没有随 A 的 teleport 更新。

## 修复

`tools/selfplay-bridge.mjs` 的 `scriptedB`：

- 每 200 ms 用 RCON 读取 A 的实际坐标：

```text
data get entity @e[type=player,name=SelfPlayA4,limit=1] Pos
```

- 用服务器坐标作为 B 的目标位置（`targetPos`）；
- 距离、lookAt、攻击合法性检查都用 `targetPos`；
- `bot.attack(target)` 仍用原实体对象，实体 id 不变。

## 结果

5 局测试：

```text
ep  win  steps  A_HP  B_HP
0   no   120    14    20
1   no    34    20    20
2   no   120    14    20
3   no   120    14    20
4   no   120    14    20
```

- **B 已经能打到 A**（A 从 20 掉到 14），不再是双方满血；
- A 仍然 0/5，说明是策略打不过 B，不是 bridge 无伤害；
- 当前环境已经能产生有效战斗，才能谈 self-play 训练。

## 结论

- selfplay bridge 的“无伤害”问题已修；
- 仍需：
  1. 用这个 bridge 训练 A（170/40 接口）验证能否提升；
  2. target-head 334 的双策略 selfplay 仍需 multi-agent bridge；
  3. multi-agent bridge 未实现。

## 下一步

1. 用现有 selfplay bridge 跑 2k A 训练，确认 A_HP/B_HP 有学习信号。
2. 实现 2-bot multi-agent bridge（target-lock 8 头）。
3. 随机化 50 种子复评。
