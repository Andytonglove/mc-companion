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
  - 接收 target index + 9 头动作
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
{"cmd":"reset","options":{}}
{"cmd":"step","target":1,"action":[1,0,3,1,1,0,0,0,0]}
```

返回：

```json
{
  "obs": [40],
  "entities": [...],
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
observation_space = 73
action_space = (5,3,3,7,3,2,2,2,2,3)
```

smoke：

```text
reset -> 2 targets, 20/20 health
obs 73
action_masks = [1,1,1,1,1]
step 正常
```

## 限制

- 当前只做 1v2 zombie；混编未测；
- target index 由 `MM_TARGETS` 的生成顺序固定；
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
