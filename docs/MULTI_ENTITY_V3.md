# 多实体战斗 v3：已实现切片与剩余缺口

## 已实现

- `tools/selfplay-bridge.mjs`
  - 返回 `entities` / `entitiesB`，最多 `SP_ENTITY_SLOTS`（默认 4）个实体；
  - `step` 接受 `targetA` / `targetB`，按实体 id 选择目标；
  - 不改旧 40 维 obs 协议。
- `rl/src/mc_rl/multi_entity.py`
  - 102 维多实体观测：self 7 + K=4 × 23 + team 3；
  - self 块含绝对 `self_yaw`；实体槽含 present/team/type/distance/相对位置/**bearing sin-cos**/速度/height/health/**inAttackRange**/**visible**/**isCurrentTarget**/threat；
  - target mask 按存活/友方过滤；
  - target head + 9 头动作空间：`(5,3,3,7,3,2,2,2,2,3)`。
- `rl/src/mc_rl/multi_entity_env.py`
  - `MultiEntitySelfPlayEnv`：把 bridge 单目标 40 维升级为多实体 102 维；
  - target head 选择槽位后先映射到实体 id 再传到 bridge（`targetA`）；
  - 可选 `opponent_path` 用独立冻结策略做 B，未提供时仍是镜像模式（仅采数用）；
  - 已实服 smoke：1 个实体、target 选择、step 正常。
- `rl/tests/test_multi_entity.py`：形状、mask、target 拆分测试。

## 仍未实现（真实缺口）

1. **多实体奖励/血量**
   当前 bridge 的 reward/胜负仍只按 A/B 计算；1v2 攻击第三方实体没有正确 reward/health 跟踪。

2. **多 bot / 队伍**
   bridge 仍是 A/B 两 bot；2v2/3v3 需要多 bot controller 或每 bot 独立 bridge + team 语义。

3. **多实体策略网络**
   目前只有观测/动作契约；还没有 entity attention + target head + 单 action head 的 SB3 策略。

4. **多 mob 生成**
   需要 arena/reset 支持一次生成 K 个 mob，并返回每个 mob 的 health/事件。

5. **课程与门控**
   1v2/2v2/3v3 的训练课程、对手池、团队奖励、独立种子评估都还没有。

## 下一步顺序

1. 单 mob + 1v2 奖励/血量跟踪；
2. 多实体策略网络（attention + target head）；
3. 1v2 训练与门控；
4. 多 bot 2v2；
5. 3v3 + 混合类型。
