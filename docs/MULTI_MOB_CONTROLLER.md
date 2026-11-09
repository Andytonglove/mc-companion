# Multi-mob controller（1vK）

## 目的

现有 `RlEpisodeController` 是单目标：一个 `mc_rl_target`、一个 UUID、一个 health。
`multi-mob controller` 负责 1v2/1v3 的服务端 episode：

```text
reset:
  - 清场
  - 重置 bot / 装备
  - spawn K 个 mm_target
  - 记录每个目标的 tag / entity id / health

step:
  - 接收 target entity id（兼容旧的 1-based index）+ 9 头动作
  - 只攻击选中目标
  - RCON 读取每个目标 health
  - per-target damage / kill
  - 多目标 reward / done
```

## 实现

```text
tools/multi-mob-bridge.mjs
```

启动：

```bash
MM_SERVER_PORT=25567 \
MM_RCON_PORT=25576 \
MM_RCON_PASSWORD_PATH=.server-rl/server.properties \
MM_TCP_PORT=8910 \
MM_TARGETS=2 \
MM_TARGET_TYPE=zombie \
node tools/multi-mob-bridge.mjs
```

协议：

```json
{"cmd":"reset","options":{"assist":true}}
{"cmd":"step","targetId":123,"action":[1,0,3,1,1,0,0,0,0,0]}
```

返回：

```json
{
  "obs": [40],
  "entities": [...],
  "selfYaw": 0.0,
  "reward": -0.005,
  "done": false,
  "info": {
    "selectedTarget": 1,
    "damageByTarget": {"0": 6},
    "kills": [],
    "alive": 2,
    "targets": [{"index":0,"health":14},{"index":1,"health":20}]
  }
}
```

## Python env

```text
rl/src/mc_rl/multi_mob_env.py
MultiMobEnv
observation_space = 102
action_space = (5,3,3,7,3,2,2,2,2,3)
```

smoke：

```text
reset -> 2 targets, 20/20 health
obs 102
action_masks = [1,1,1,1,1]
step 正常
```

## 限制

- 当前只做 1v2 zombie；混编未测；
- target 槽位先把实体 id 传给 bridge，再由 bridge 按 id 找实体；不再依赖 `MM_TARGETS` 的生成顺序；
- `assist=true`（默认）先 `lookAt` 选中目标再叠加 yaw/pitch 残差；`assist=false` 时策略自己转；
- 尚未接入 PPO 训练；
- 尚未做 2v2 多 bot。


## 1v2 PPO smoke（2026-11-07）

```text
MultiMobEnv + RecurrentPPO
2,048 步
3.37 steps/s
```

评估 5 局：

```text
0/5 胜
target0: 2–6 HP
target1: 20 HP
```

结论：

- 训练管线通了；
- 2k 步远不够；
- target head 没学会切换目标；
- 下一步必须先做 1v2 BC/教师，再做 PPO，而不是从零 PPO。


## target 索引约定（2026-11-07 修正）

`MultiMobEnv` 的 action target 使用 1-based：

```text
0 = 无目标
1 = target 0
2 = target 1
```

bridge 内部映射到 0-based target 数组。此前 bridge 按 0-based 接收，导致 target=1 实际打第二个目标，已修复。

## 1v2 规则教师现状

`rl/src/mc_rl/multi_mob_teacher.py`：

```text
选最低血量目标
1-based target
靠近 + 攻击
```

实测：

```text
能打到 target0 2–3 HP
未能击杀 target0
target1 未打
```

结论：teacher 的追击/攻击节奏还不够，不能直接用于 BC。下一步先修 teacher（攻击距离/冷却/追击），再采集。


## static target 模式（2026-11-07）

`MM_STATIC=1` 让 1v2 目标保持 `NoAI:1b`，用于 teacher/BC 数据采集。

实测：

```text
target0: 1.58 HP
target1: 20 HP
kills: 0
```

结论：即使目标静止，teacher 仍无法补最后一刀，说明问题在攻击执行/距离/命中，而不是目标移动。先修攻击链路，不能采 BC。


## Direction-head 1v1 验证（2026-11-08）

不做 target head；92 维原生 combat obs，动作仅 9 头：

```text
forward / strafe / yaw / pitch / attack / shield / jump / sprint / use
```

yaw/pitch 即 direction head；关闭 autoaim。

教师：

```text
30 局 skeleton
25 胜
```

BC：

```text
92 维 RNN BC
loss 1.0 → 0.5458
```

评估（独立种子，无 autoaim）：

| 对手 | 结果 |
|---|---:|
| skeleton | 17/20 |
| zombie | 10/10 |
| creeper | 10/10 |

结论：**direction head 可学**，1v1 不需要 target head；后续可把同一方向头扩到 1v2。


## 2026-11-09 动作/观测修复

- 9 头战斗动作的 yaw/pitch 改为中位索引：yaw 0..6 = `[-15,-5,-1,0,1,5,15]` 度（中性 3），pitch 0..2 = `[-10,0,10]` 度（中性 1）；executor、Python teacher、两个 bridge 现在共用同一张表。
- `obs40` 不再硬编码 `yawError=0` / `cooldown=1`：目标血量、距离、yaw/pitch 误差、冷却、in-range、速度、边缘、aim arc 都会填。
- `entitiesFor` 只收战斗实体（目标/玩家/mob/hostile/animal），按距离排序，slot 不再被掉落物/箭占位。
- 选中目标死亡/为 0 时仍执行移动/盾/跳/冲刺；不再整步 no-op。
- 攻击统一走 `tools/combat-rules.mjs`：range 3.2、|yaw|<0.22、|pitch|<0.5、cooldown 13 tick、iron_sword、LOS（raycast）。
