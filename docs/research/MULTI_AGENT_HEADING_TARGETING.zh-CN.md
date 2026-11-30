# 多v多游戏 RL 中的「朝向」与「索敌」：社区做法调研

> 调研范围：RTS（StarCraft II）、MOBA（Dota 2 / 王者荣耀）、FPS/3D（Doom / Quake III）、网格多智能体（Neural MMO）、Minecraft（MineRL / VPT / MineDojo）。
> 时间跨度 2016–2026，重点是 2019 年后有论文或官方代码可查的工作。
> 证据标注：`[论文]` 原文定义；`[代码]` 官方实现；`[机制]` 游戏机制事实；`[推断]` 本文分析。文末附全部链接。

---

## 0. 先给结论

1. **朝向要不要进动作空间，由「命中判定是否要求朝向对齐」决定。**
   SC2、Dota 2、王者荣耀的普通攻击不需要面朝目标（引擎会在出手时自动转身），所以这些工作从不把朝向当动作；FPS 和 Minecraft 的攻击是「准星射线」，朝向就是动作本身。`[机制]`

2. **索敌有两条成熟路线：离散目标 id（候选集 + mask）和注意力指针（attention over entities）。**
   两者都建立在「实体列表」上，不是让 CNN 从像素里隐式选目标；区别只是打分函数是 one-hot 还是 attention。`[论文]`

3. **Minecraft 近战是两者的混合体**：既像 MOBA 需要多目标选择/集火，又像 FPS 需要把视角对上去。社区没有现成的「Minecraft 多v多 PvP RL」标准答案；工程上最稳的拆法是
   **target 头负责「选谁」+ 朝向控制/辅助瞄准负责「对准」+ 攻击合法性门控负责「什么时候能打」**，
   而不是让一个连续策略同时学瞄准和选目标。`[推断]`

---

## 1. 代表系统对照表

| 系统 | 机制上要求面朝吗 | 朝向怎么表示 | 索敌怎么表示 | 关键数字 |
|---|---|---|---|---|
| **SMAC**（SC2 微操） | 否，SC2 普攻全向 | 不建模；移动是 4 个基本方向 | 离散：`attack` = 敌人索引；可用性 mask 只放开「活着且在射程内」的敌人 | `n_actions = 6 + n_enemies`（no-op/stop/4 向移动 + 每个敌人） |
| **SMACv2** | 同 SMAC | 同 SMAC | 同 SMAC，只把兵种与出生点随机化 | 同上 |
| **AlphaStar** | 否，攻击不需要面朝 | 不显式建模；移动是点目标 | 6 个自回归头：action type / delay / queued / selected units / **target unit** / target location；target unit 是对实体做 attention 打分 | 564 × 128 × 2 × 512 × 512 × 256×256 |
| **OpenAI Five**（Dota 2） | 否，引擎按 turn rate 自动转身 | 不显式；转身由引擎完成 | primary action（均值 8.1 个可选）+ delay(4) + unit selection(**189**) + offset(**81**=9×9)；action filter 过滤非法 primary，无效单位目标→no-op | 每步 8k–80k 个可选动作（上界约 1.8×10⁶） |
| **JueWu 1v1**（王者荣耀） | 普攻自动面向；技能方向是参数 | 不显式；技能方向用 `offset_x/offset_y` 表达 | **target attention**：query 来自 LSTM 输出，key 是单位编码；action mask；控制依赖解耦（button / target / offset 独立头） | 100+ 离散动作 |
| **HoK Arena**（王者 1v1） | 同上 | 同上 | 三元组：button + move offset(x,y) + skill offset(x,y) + **target unit**；target 含 none/英雄/塔/小兵；legal action mask 是性能关键 | 20 个英雄 |
| **Neural MMO 2.0** | 否（2D 网格） | 不建模 | Move 5（四向 + stay）；Attack = {style 3, target **Discrete(101)** = 100 个可见实体 + no-op}；Chebyshev 距离 ≤ reach（3）才生效，超距动作被静默丢弃 | 视野半径 7，100 个实体槽 |
| **Sample Factory**（Doom Duel/Deathmatch） | 是，命中 = 准星射线 | **独立 aim 分布**：水平 21 档（±12.5°，1.25°/档）；动作重复 2 帧提高精度 | 无 target id；`shoot` 头；Duel/Deathmatch 加武器切换/交互，组合约 1.2×10⁴ | 7 个独立动作分布（battle 用 5 个） |
| **DeepMind Quake III CTF** | 是 | 视角转动是动作的一部分（左右/上下） | 瞄准即索敌；命中射线；无 target id | 2v2，PBT/self-play |
| **VPT**（Minecraft） | 是，攻击 = 鼠标准星 | 鼠标 yaw/pitch，每轴 **11 档 foveated 分桶**（近处细、远处粗），联合 121 类；另有「是否动相机」二值门 | 无 target id；attack 是按键；瞄准从人类视频里学 | 20 个二值按键，20Hz |
| **MineRL**（Minecraft） | 是 | `camera` 连续 yaw/pitch 增量，单步可达 ±180° | 无 target id；`attack` 是按键 | 单智能体任务集 |
| **MineDojo**（Minecraft） | 是 | yaw/pitch 各 **25 档（15°/档）** | 无 target id；functional 8 选 1 含 attack；带动作掩码 | MultiDiscrete([3,3,4,25,25,8,244,36]) |

> 表中「不建模」指工作里没有把朝向作为单独的动作或状态变量，不代表游戏引擎内部没有朝向。

---

## 2. 索敌：四种表示

### 2.1 离散候选集 + mask（RTS / 网格多智能体的主流）

**SMAC** 是最干净的样板 `[代码]`：

- 动作空间 = `no-op`、`stop`、4 个方向移动、`attack enemy 0..N-1`，共 `6 + N` 个；`[代码]`
- `attack` 的可用性 mask 在每步重新计算：只有「敌人活着」且「距离 ≤ 本单位射程」才置 1，其余为 0；`[代码]`
- 观测里每个敌人给的是 `[visible, distance/sight_range, rel_x/sight_range, rel_y/sight_range, health, ...]`，**没有朝向/bearing**；`[代码]`
- 因此「索敌」就是一次带 mask 的分类，不需要朝向头。`[代码]`

**SMACv2** 保留 4 向移动 + `attack[enemy]`，但代码里留了 `conic_fov` 开关：开启后变成 12 个 30° 转向动作，攻击/视野要求目标落在 ±15° 锥内，观测增加 `own_fov_x/y`；官方发布的训练配置是 `conic_fov: False`，默认仍然不建模朝向。这是「朝向可以进动作空间、但 RTS 默认不需要」最直接的证据。`[代码]`

**Neural MMO 2.0** 把同一思路扩展到大规模多智能体 `[论文]`：

- `Attack.Target = Discrete(101)`：100 个观测到的 agent/NPC 槽 + 1 个 no-op；
- 攻击射程 3 格，等价于以自己为中心的 7×7 邻域；
- 每个 agent 每 tick 可以做「移动 + 攻击 + 用物品 + …」多个类别的动作，每类各自带参数。

**OpenAI Five** 在超大规模动作空间里也是这个结构 `[论文]`：

- `unit selection` 是 189 维离散输出，从当前可见单位里选一个；
- 攻击、指向性技能、传送都复用这个头；传送因为语义差异大，单独拆了一个 `Teleport Selection` 头；
- 非法 primary 动作由 action filter 过滤；无效的单位目标则按 no-op 处理（白掉一步），而不是从候选里 mask 掉——这是它和 SMAC 的一个区别。

**工程要点**（这些工作的共同点）：

1. 候选顺序必须稳定（按固定 id、按距离排序、或按观测槽位），否则同一目标在不同步会换索引；
2. mask 的语义要分层：**死亡/不可见/超距/在冷却**是不同原因，最好分别记录，便于诊断；
3. 候选上限固定后，超出部分要有取舍策略（最近 K 个、当前目标粘性保留、威胁优先）；
4. 目标 id 只是「意图」，执行层仍要处理「够不够得着」——SMAC 用 mask 把这两件事分开。

### 2.2 注意力 / 指针（AlphaStar、JueWu、5v5 MOBA）

**AlphaStar** 的动作是自回归的六个头 `[论文]`：

```
action type (564) → delay (128) → queued (2) → selected units (512) → target unit (512) → target location (256×256)
```

- `target unit` 在最多 512 个实体上做 attention/打分，输出仍是**离散选择**；`[论文]`
- `target location` 是 256×256 的地图网格，用于移动/地面技能；
- 移动是「点目标」，朝向由引擎根据移动方向隐式决定，不是动作。`[论文]`

**JueWu 1v1** 的 target attention 更直白 `[论文]`：

- 每个单位先过 FC 得到 unit encoding，同时拆出 attention key；
- LSTM 输出作为 query，对所有单位 key 做 attention，softmax 得到 target 分布；
- 论文明确把 `action mask`、`target attention`、`control dependency decoupling` 列为三个关键组件；
- `button`、`offset_x/offset_y`、`target` 被当作相互独立的多标签分别预测（否则标签之间的相关性会把网络带偏）。

**HoK Arena** 把同一动作语义开放成环境接口 `[论文]`：

- 动作 = `(button, move_offset_x, move_offset_y, skill_offset_x, skill_offset_y, target_unit)`；
- `target_unit` 含空目标、敌方英雄、塔、小兵；
- 论文专门验证了 legal action mask：不加 mask 时，智能体在超大动作空间里很快收敛到局部最优。`[论文]`

**AlphaStar Unplugged（2023）** 把同一接口固化成 7 个自回归参数 `[论文]`：

```
function → delay → queued → repeat → unit_tags → target_unit_tag → world
```

- `unit_tags` / `target_unit_tag` 用 pointer network 从单位集合里「指」出来，而不是一个固定大小的分类头；
- `target_unit_tag` 与 `world` 互斥（没有动作同时用两者）；每步 logits 按合法集合 mask；
- `unit_tags` 实际是连续采样 64 次，因此一次可以选多个单位。`[论文]`

**腾讯 5v5 MOBA（NeurIPS 2020，外界常称 JueWu 5v5；论文本身未用该名）** 把动作拆成 what / who / how `[论文]`：

- `what` = 技能/动作类型，`who` = 目标单位（用 target attention），`how` = 方向/偏移；
- 头之间按独立假设处理，配合 action mask 抑制无效探索；消融显示 mask 明显缩短训练且不降胜率。`[论文]`

**共同点**：attention 只是「打分函数」，最终仍是离散选择；它解决的是「候选数量可变、需要利用实体特征」，不是「连续瞄准」。

### 2.3 连续瞄准（FPS / Minecraft）

**Sample Factory** 的 Doom 智能体 `[论文]`：

- 把动作拆成 **7 个独立分布**（移动、横移、水平瞄准、垂直瞄准、射击、冲刺等），同一帧可以「前进 + 横移 + 开枪」；
- 水平瞄准理论连续，实际按 **1.25° 档、±12.5° 共 21 档**离散；battle 场景只用到其中 5 个头；
- Duel/Deathmatch 再加上武器切换和交互，组合数约 1.2×10⁴；
- 动作重复 2 帧（而不是常见的 4 帧）以换取更精细的移动和瞄准；
- 没有「敌人 id」这个动作——打不打得中取决于准星是否对上。`[论文]`

**VPT** 把 Minecraft 的原生键鼠接口完整保留 `[论文]`：

- 鼠标 X/Y 分别改 yaw/pitch，采用 **11 档 foveated 分桶**：小位移分得细、大位移分得粗；
- 其余是二进制按键（前进、攻击、使用等）；
- 没有 target head；「索敌」完全隐含在「把鼠标移过去」里；
- 论文的结论之一是：在原生键鼠接口下，从零 RL 几乎学不动，必须先用人类视频做行为先验。`[论文]`

**MineRL** 同理：`camera` 是连续 yaw/pitch 增量（单位度，单步可达 ±180°，等于没有 turn rate 限制），`attack` 是按键，没有目标 id。`[论文]`

**MineDojo** 给的是更粗的离散相机：yaw/pitch 各 **25 档（15°/档）**，functional 动作 8 选 1（含 attack），并显式维护 functional / argument / equip 三类动作掩码。`[论文]`

更早的 **Project Malmo** 是速率型命令接口：`turn`/`pitch` 给 [-1,1] 的角速度命令（实际角速度由 `turnSpeedDegs` 决定），没有 `lookAt` 动作；攻击不带目标参数，靠 `ObservationFromRay` 判断目标是否在 reach 内。`[代码]`

### 2.4 因子化 / 自回归动作（大动作空间的通用解）

| 系统 | 分解顺序 | mask 位置 |
|---|---|---|
| AlphaStar | type → delay → queued → units → target unit / location | 每级之后按动作类型屏蔽无关参数 |
| AlphaStar Unplugged | function → delay → queued → repeat → unit_tags → target_unit_tag / world | 每步按合法集合 mask；target 与 world 互斥 |
| OpenAI Five | primary → delay / unit selection / offset | action filter + 按 primary 屏蔽无关参数 |
| HoK Arena | button → move offset / skill offset / target | legal action mask |
| JueWu | button / target / offset 多标签并行 | 每个标签各自的 mask |

要点 `[论文]`：

- 「先选做什么，再选对谁/朝哪」能把一个巨大的联合动作空间拆成几个小分类；
- 每个子头只在语义相关时才计算 loss，否则梯度是纯噪声（OpenAI Five 明确说会 mask 掉无关参数的梯度）；
- 非法组合直接按 no-op 处理，比让策略学会「不要选」更稳。
- JueWu 1v1 是**非自回归**的多标签并行（每个 label 独立 value 头），和 AlphaStar 的自回归链相反；两条路线都有成功案例，选择取决于动作头之间是否有强依赖。`[论文]`

### 2.5 怎么选（决策表）

```
命中是否要求朝向对齐？
├─ 否（SC2 / Dota / 王者 / 网格） → 朝向不进动作空间
│    ├─ 目标数固定且少（≤10） → 离散 id + mask（SMAC）
│    ├─ 目标数可变、实体有特征 → attention 指针（AlphaStar / JueWu）
│    └─ 需要集火/协同 → 再加 agent id、队友目标、centralized critic
└─ 是（FPS / Minecraft） → 朝向必须进动作空间
     ├─ 单一目标、追求精度 → 纯连续/细分桶瞄准（VPT / MineRL）
     └─ 多目标 + 需要选谁 → target 头 + 朝向控制/辅助瞄准（本文建议的混合）
```

---

## 3. 朝向：三种表示

### 3.1 朝向作为动作（FPS / Minecraft）

- **离散转向**：Sample Factory 的 aim 分布、VPT 的 11 档鼠标、MineRL 的连续 camera；
- **turn rate 限制**：引擎限制每 tick 最大转角，动作只能「转一点」；这也是为什么 Sample Factory 要用动作重复 2 帧来换精度；
- **朝向与移动解耦**：Minecraft 里身体朝向（移动方向）和头部朝向（视角）是两个量，攻击射线用的是头部朝向。`[机制]`

**精度是核心矛盾**：离散档位越粗，越容易「看着目标却打不中」。VPT 的 foveated 分桶、Sample Factory 的动作重复，都是在不增大动作空间的前提下提高近距离精度。

### 3.2 朝向不进动作（RTS / MOBA）

- SC2 单位普攻不要求面朝，朝向只影响外观/少数技能；`[机制]`
- Dota 2 英雄有 turn rate，但「攻击某个单位」这条命令会由引擎自动转身，策略只选目标；`[机制]`
- 王者荣耀普攻自动面向，技能方向通过 `offset_x/offset_y` 参数表达，而不是「朝向状态」。`[论文]`

结论：**当引擎代劳转身时，索敌 id 就足够了；朝向头是多余的。** 这也解释了为什么 RTS/MOBA 的论文里几乎看不到 heading 变量。

### 3.3 朝向只进观测（不改动作空间）

- SMAC 给的是相对坐标 `rel_x/rel_y`，不是相对本体的 bearing；因为 SC2 不需要朝向，这样够用；`[代码]`
- Minecraft 系工作通常给 `yawError`、`sin/cos yawError`、`pitchError`、`distance`、`inAttackRange` 等；这类特征让策略知道「还差多少角度」；`[代码]`
- AlphaStar 用实体编码 + 空间地图，让网络自己学出「目标在哪个方向」。`[论文]`

**一个常被忽略的点**：如果索敌头要同时比较多个目标，给「每个候选的相对 bearing（sin/cos）+ 距离 + 是否在攻击锥内」比给世界坐标 `dx/dz` 更有用——前者直接对应「我要转多少度」，后者需要网络自己结合自身 yaw 去算。`[推断]`

### 3.4 自动转身 / 辅助瞄准（工程折中）

- Dota/HoK 是引擎级 auto-face；
- Minecraft 的开源 bot 常用 `lookAt(target)` 这类原语，把「对准」交给脚本，策略只负责「选谁/何时打」；
- 这等于把朝向问题外包，代价是策略学不到「自己对准」的能力，换目标/换武器/换延迟时容易失效。`[推断]`

---

## 4. 多智能体层：目标分配与协同

1. **共享策略 + agent id**：SMAC 给每个 agent 的观测拼 agent id one-hot；Neural MMO 观测里有 `AgentId`。这样同一个策略可以条件化到不同个体。`[论文]`
2. **集中式 critic**：MAPPO/VDN 类方法用全局状态训练 critic、局部观测执行 actor；对「集火」「掩护」这类协同最直接。`[论文]`
3. **目标分配**：显式做法是高层选目标、低层执行；隐式做法是把队友的目标/位置放进 target head 的输入，让策略自己学会避免重复集火或故意集火。`[推断]`
4. **目标数变化**：固定 K 个槽位 + `present` mask 是主流；死亡/离场置 0，新目标复用空槽；要保证 id 跟踪稳定（Neural MMO 用实体列表索引，SMAC 用固定敌人 id）。`[论文]`
5. **自博弈/种群**：OpenAI Five 打了 10 个月；AlphaStar 用 league；Sample Factory 用 PBT；Quake CTF 用 PBT。多v多里对手分布比单 agent 更重要。`[论文]`
6. **评估**：除了胜率，至少看「每个目标的伤害分布、目标切换次数、集火率、首次命中时间、无效攻击率」——否则「赢了但 target 头没学会」会被胜率掩盖。`[推断]`

---

## 5. 近年补充：2020–2026

- **SMACv2（2022/2023）**：程序化生成兵种组合与出生位置，专门考泛化；默认动作接口不变（离散目标 id + mask），但代码留了 `conic_fov`（12×30° 转向 + ±15° 锥形射界）作为可选实验开关，官方配置默认关闭——离散 id 仍是事实标准。`[代码]`
- **AlphaStar Unplugged（2023）**：把 AlphaStar 的动作接口固化成离线 RL 基准；7 参数自回归、`target_unit_tag` 用 pointer network、按合法集合 mask。`[论文]`
- **Neural MMO 2.0（2023）**：128 agent、任务系统；目标仍是「观测实体列表下标」，说明大规模多智能体也偏好指针式索引，而不是连续瞄准。`[论文]`
- **腾讯 5v5 MOBA（NeurIPS 2020）**：what/who/how 分层动作头 + target attention + action mask，是 MOBA 多v多侧最接近「5v5 全图」的公开描述。`[论文]`
- **层级空战 MARL（2025）**：高层选目标、低层执行控制，验证「目标选择放在粗时间尺度」可行。`[论文]`
- **Minecraft 侧不是 RL**：MineLand（2024，LLM 多智能体）与 PillagerBench（2025，LLM 竞争性团队）都把「攻击谁」交给代码/语言层直接指名实体（Mineflayer API），不是端到端 RL 学出来的；TeamCraft（2024/2025）是协作向多模态多智能体基准。`[论文]`
- **一个空白**：截至 2026-11，检索不到公开的「Minecraft 多v多 PvP 端到端 RL」论文或基准；最接近的是单智能体 VPT/MineRL 与 LLM 多智能体 MineLand/PillagerBench。`[检索结论]`

---

## 6. 对 mc-companion 的映射与建议

### 6.1 现状（代码事实）

- 单目标战斗：`ACTION_NVEC_COMBAT = (3,3,7,3,2,2,2,2,3)`，9 个头，含 `yaw`（7 档）、`pitch`（3 档）；观测 92 维，含 `yawError`、`pitchError`、`sin/cos yawError`、`distance`、`inAttackRange`、`visible`、`attackCooldown`。`[代码]`
- 1vK：`MULTI_ACTION_NVEC = (5, 3,3,7,3,2,2,2,2,3)`，第一个头是 target（4 槽 + none）；观测 102 维 = self 7（含 selfYaw）+ 4×23（含 bearing/inRange/visible/isCurrentTarget/threat）+ team 3。`[代码]`
- 多实体 slot 特征是 `present/isPlayer/isAlly/type/distance/dx/dz/dy/vx/vz/vy/height/health`，**没有相对 bearing、没有 in-range/visible 标志**。`[代码]`
- `multi-mob-bridge` 每步先 `bot.lookAt(选中目标)`，再叠加 `yawHead` 偏移（-3..+3 × 0.2 rad），攻击在 `dist <= 3.2` 时直接 `bot.attack(target)`。`[代码]`
- 已知问题：
  - Stage 0 的 autoaim 7 档在近距离/移动目标上反复错过 `attackLegality` 的 yaw/pitch 容差，导致 11/20 → 0/20；`[代码]`+`[文档]`
  - 1v2 PPO smoke（2k 步）里 target 头没学会切换目标；`[文档]`
  - 1v2 的 target mask 只按「槽位有没有实体」置 1，不区分死亡/超距/不可见。`[代码]`

### 6.2 建议 A：把 target 头做成「候选集 + mask + 方位特征」

1. **候选**：4/8 个最近（或可见）敌人，按距离排序；当前目标做「粘性保留」，避免槽位抖动。
2. **每个 slot 增加**：
   - `bearing_sin`、`bearing_cos`（实体方向与自身 yaw 的夹角，注意用 Minecraft 的 yaw 符号约定）；
   - `in_attack_range`、`in_front_cone`（例如 |bearing| < 60°）；
   - `visible`、`is_current_target`、`attacking_me`（仇恨）；
   - 保留现有 `distance/dx/dz/dy/health/type/velocity`。
3. **mask 语义**：
   - target 头：只 mask「死亡/为空/已离场」——超距目标仍应可选，因为 target 也是移动/追击的意图；
   - attack 头：单独 mask「不在射程 / 不在攻击角 / 冷却未满 / 不可见」。
4. 这样 target 头不需要从 `dx/dz` 反推「该往哪转」，和 SMAC/Neural MMO 的「候选 + mask」、AlphaStar 的「实体 attention」是同一类结构。`[推断]`
5. **切换滞后**：2-tick 控制下 target 头容易在两个目标间抖振；加「连续 N 帧确认」或小幅切换惩罚，或把上一目标作为 slot 特征（`is_current_target`）让策略自己学粘性。`[推断]`
6. **不要把「不在攻击角」的目标从 target 头 mask 掉**：Minecraft 的 target 同时是转向目标，背后的敌人也必须可选；角度只用于 attack 头的 mask。`[推断]`

### 6.3 建议 B：朝向头两级化 + 辅助瞄准退火

- **粗转 + 细瞄**：yaw 用 8/12 档覆盖 ±180°，pitch 用 5 档；或者保留 7 档但把档位改成**相对角度**（±2°/±8°/±25°/±60°）而不是固定像素式偏移。
- **二值门 + 幅度头**：VPT 先用一个二值头决定「动不动相机」，再在 121 类里选幅度；对 2-tick 这种低频控制，先学「要不要转」通常比直接学「转多少」容易。`[论文]`
- **对准由执行层兜底**：选中目标后先 `lookAt` 精确对准，策略学「小残差」；把「assist 是否生效、assist 后的 yaw/pitch 残差」作为观测特征暴露给策略。RTS/MOBA 的默认答案就是「转身交给引擎」（SMAC 连转向动作都没有），MC 的桥接层已经在做同样的事；区别只是 SC2/Dota 的转身是游戏机制，MC 的 `lookAt` 是工程辅助。`[论文]`+`[代码]`
- **退火 + 双轨评估**：训练早期 assist 强，按训练进度/评估胜率逐步降低 assist 概率；至少保留「assist on / assist off」两组独立种子评估，否则无法判断策略是否真的学会了对准。纯 auto-face 会丢掉 PvP 的走位/微操，是否完全退火取决于目标是「打 mob」还是「打人」。`[推断]`
- **攻击合法性前置**：在 env 里显式给 `can_attack`（角度/距离/冷却/视线），并在 attack 头做 mask；这比让策略从「攻击了但没伤害」的日志里反推要高效。
- 参考 VPT 的 foveated 分桶：小角度分得细，是「不增大动作空间但提高近距离精度」的成熟做法。`[论文]`

### 6.4 建议 C：target 头冷启动与课程

- **先 BC/DAgger 教师，再 PPO**：教师规则可以是「优先残血 > 正在攻击我的 > 最近的」；1v2 的 2k 步 PPO 学不会切换，和社区「大动作空间先模仿再 RL」的经验一致（VPT、JueWu 的 SL 预训练、OpenAI Five 的模仿初始化）。`[论文]`+`[推断]`
- **课程解耦**：
  - 目标数 1 → 2 → 3；
  - 目标间距/出生距离；
  - 目标类型混编（僵尸/骷髅/蜘蛛）；
  - 朝向 gate 与目标数分开升，不要同时加难度。
- **奖励**：对「选中目标的伤害」给主要信号，击杀给终局信号；集火/切换只在有明确指标时加小权重，避免 shaping 把目标头带偏。
- **验收**：固定 20 个独立种子，记录胜率、每目标伤害、切换次数、首次命中时间、无效攻击率；训练期成功率不算数。`[约定]`

### 6.5 建议 D：NvN 的多智能体层

- 共享策略 + agent id / role embedding；每个 agent 的 target 头独立输出；当前 `K_ENTITIES=4`（含队友），NvN 要扩到 8/16 槽并区分 enemy/ally 类型；
- 若上 MAPPO/centralized critic，target head 的输入可加「队友当前目标」的 one-hot，让「集火/分火」变成可学的协同行为；
- 先打脚本对手，再 self-play；self-play 的对手池要留历史版本，避免只克当前对手；
- 目标数从 1v1 → 1v2 → 2v2 逐步加，别直接从 2v2 冷启动。`[推断]`

---

## 7. 参考（按系统）

**StarCraft II / RTS**
- SMAC 代码（动作空间与 mask 的原始定义）: https://github.com/oxwhirl/smac/blob/master/smac/env/starcraft2/starcraft2.py
- SMAC 论文: https://arxiv.org/abs/1902.04043
- SMAC 动作空间文档: https://github.com/oxwhirl/smac/blob/master/docs/smac.md
- SMACv2: https://arxiv.org/abs/2212.07489
- SMACv2 配置（`conic_fov` 默认 False）: https://github.com/oxwhirl/smacv2/blob/main/smacv2/examples/configs/sc2_gen_terran.yaml
- AlphaStar（Nature）: https://www.nature.com/articles/s41586-019-1724-z
- AlphaStar 扩展数据（动作参数、512 实体）: https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf
- mini-AlphaStar（六头自回归复现）: https://arxiv.org/abs/2104.06890
- Rethinking of AlphaStar（动作空间维度表）: https://arxiv.org/abs/2108.03452

**MOBA**
- OpenAI Five（Dota 2）: https://arxiv.org/abs/1912.06680
- JueWu 1v1（王者荣耀，target attention / action mask）: https://arxiv.org/abs/1912.09729
- JueWu 1v1（AAAI 2020）: https://ojs.aaai.org/index.php/AAAI/article/view/6144
- HoK Arena（动作三元组 / legal action mask）: https://arxiv.org/abs/2209.08483
- HoK3v3 环境: https://openreview.net/pdf/077213b319d8d082ef32827aca82b335d248a829.pdf

**网格多智能体**
- Neural MMO 2.0: https://arxiv.org/abs/2311.03736
- Neural MMO 2.0 文档（动作空间定义）: https://neuralmmo.github.io/_build/html/rst/game_wiki.html
- NeurIPS 2022 Neural MMO Challenge（动作表）: https://proceedings.mlr.press/v220/liu23a.html

**FPS / 3D**
- Sample Factory（Doom，7 个独立动作分布 / 水平瞄准 1.25°×21 档 / 动作重复 2 帧）: https://arxiv.org/abs/2006.11751
- ViZDoom 上的早期 FPS 动作空间（turn left/right + attack）: https://arxiv.org/abs/1609.05521
- DeepMind Quake III CTF: https://www.science.org/doi/10.1126/science.aau6249
- Quake III CTF 官方博客: https://deepmind.google/blog/capture-the-flag-the-emergence-of-complex-cooperative-agents

**5v5 MOBA / 近期工作**
- Towards Playing Full MOBA Games with Deep RL（腾讯 5v5，what/who/how 分层头）: https://proceedings.neurips.cc/paper/2020/file/06d5ae105ea1bea4d800bc96491876e9-Paper.pdf
- AlphaStar Unplugged（7 参数自回归 / pointer network）: https://arxiv.org/abs/2308.03526
- 层级空战 MARL（2025，高层选目标 + 低层控制）: https://arxiv.org/abs/2505.08995
- MARL in Games 综述（2025）: https://www.mdpi.com/2313-7673/10/6/375

**Minecraft**
- VPT（11 档 foveated 鼠标 / 二值门 / 无 target head）: https://arxiv.org/abs/2206.11795
- VPT 官方博客: https://openai.com/index/vpt
- MineRL（连续 camera）: https://arxiv.org/abs/1907.13440
- MineDojo（25 档 yaw/pitch + 动作掩码）: https://arxiv.org/abs/2206.08853
- Project Malmo（命令式 turn/attack，无 lookAt）: https://github.com/microsoft/malmo
- Minecraft Wiki：近战攻击（3 格交互距离、冷却、视线）: https://minecraft.wiki/w/Melee_attack
- MineLand（LLM 多智能体，代码指名实体攻击）: https://arxiv.org/abs/2403.19267
- PillagerBench（2025，LLM 竞争性团队基准）: https://arxiv.org/abs/2509.06235
- TeamCraft（2024/2025，多模态多智能体协作基准）: https://arxiv.org/abs/2412.05255

**项目内证据**
- `rl/src/mc_rl/env.py`（`ACTION_NVEC_COMBAT`、92 维战斗观测）
- `rl/src/mc_rl/multi_entity.py`（4 槽位、`TARGET_NVEC=5`、target mask）
- `rl/src/mc_rl/multi_mob_env.py`（102 维观测、10 头动作）
- `tools/multi-mob-bridge.mjs`（每步 lookAt + yawHead 偏移 + 3.2 格攻击）
- `docs/archive/rl-v3-typed/CURRICULUM_STAGE0_DIAGNOSIS.md`（autoaim 7 档错过容差）
- `docs/archive/rl-v3-typed/MULTI_MOB_CONTROLLER.md`（1v2 target 头未学会切换）
