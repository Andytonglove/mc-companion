# 开源 NvN / 多智能体方案调研（2026-11-16）

## 结论先行

处理“实体数量可变、目标可变、队友/对手可变”的主流做法是：

1. **entity-set encoder**：每个单位/实体一个 token；
2. **attention / transformer** 聚合实体；
3. **LSTM** 处理部分可观测与时间；
4. **auto-regressive / pointer action head** 选择单位与目标；
5. **league / population self-play**，而不是只对固定脚本 teacher 做 BC。

## 项目对比

| 项目 | 变长实体处理 | 动作/目标 | 训练 | 开源情况 |
|---|---|---|---|---|
| **AlphaStar** | entity encoder + transformer torso | auto-regressive：action type → selected units → target unit（pointer）→ location | 人类 replay 模仿 → league RL（main、main exploiter、league exploiter、PFSP） | 原版完整 league 代码未开源；Unplugged 开源架构/数据/监督学习，mini-AlphaStar/DI-star/TStarBot-X 是复现 |
| **OpenAI Five** | 固定 5 hero，共享网络 + 每 hero LSTM | 独立语义头（delay/action/x-y） | 纯 self-play PPO，大规模分布式 | 未发现开源代码 |
| **Neural MMO** | entity set + soft attention；action argument attention | 对候选 action argument 做 attention 选择 | PPO / CleanRL / PufferLib，多智能体 | 开源，MIT；可变实体、可变 action 参数 |
| **SMAC / PyMARL** | 固定最大单位数 + padding | 离散动作，无 pointer | QMIX/COMA/VDN/IQL/QTRAN | 开源；适合 cooperative MARL baseline |
| **DI-star** | entity encoder（多模态实体特征）+ Transformer + LSTM | sequential multi-unit selection + delay/queued heads | 监督 + league/分布式 self-play | 开源，AlphaStar 风格，最接近本任务 |
| **mini-AlphaStar** | AlphaStar 小规模复现 | AlphaStar 风格 | BC + RL + main/exploiter/PFSP | 开源，PyTorch，代码可读性最好 |
| **TStarBot-X** | AlphaStar 风格 | AlphaStar 风格 | 1 main + 2 main exploiter + 2 league exploiter，小算力 | 论文称代码/权重公开 |
| **Melting Pot** | 环境侧 N-player、非对称角色 | 角色专属 | 种群训练 + 零样本评估 | 环境开源；报告中的 ACB/V-MPO/OPRE 实现未开源 |
| **AlphaStar Unplugged** | AlphaStar 架构 | 离线数据 | offline RL / 监督 | 开源架构、数据管线、监督 agent |

## 关键参考

- AlphaStar：entity encoder + transformer + deep LSTM + pointer/auto-regressive head；league 含 main agents、main exploiters、league exploiters，PFSP 按胜率采样对手。  
  [Nature 论文](https://www.nature.com/articles/s41586-019-1724-z) · [DeepMind blog](https://deepmind.google/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning)
- OpenAI Five：5 个 hero 共享网络、各自 LSTM；纯 self-play PPO；固定 5v5 结构，不是 entity-set encoder。  
  [OpenAI Five](https://openai.com/index/openai-five) · [Dota 2 paper](https://cdn.openai.com/dota-2.pdf)
- Neural MMO：entity set + soft attention + action-argument attention，适合可变实体/可变动作参数。  
  [Neural MMO 2.0 paper](https://arxiv.org/html/2110.07594) · [repo](https://github.com/NeuralMMO/environment)
- SMAC / PyMARL：固定最大单位数 + padding，QMIX/COMA 等 cooperative MARL baseline。  
  [SMAC](https://github.com/oxwhirl/smac) · [PyMARL](https://github.com/oxwhirl/pymarl)
- DI-star：entity encoder + Transformer + LSTM + sequential multi-unit selection，AlphaStar 风格开源实现。  
  [DI-star](https://github.com/opendilab/DI-star)
- mini-AlphaStar：小规模 AlphaStar 复现，含 BC/RL/league/PFSP，最适合读代码。  
  [mini-AlphaStar](https://github.com/liuruoze/mini-AlphaStar)
- AlphaStar Unplugged：架构/数据管线/监督学习开源。  
  [repo](https://github.com/google-deepmind/alphastar) · [paper](https://arxiv.org/pdf/2308.03526)
- Melting Pot：N-player、非对称角色、population/零样本评估。  
  [repo](https://github.com/google-deepmind/meltingpot) · [paper](https://arxiv.org/html/2211.13746v6)
- TStarBot-X：小算力 AlphaStar 风格 league 复现。  
  [paper](https://arxiv.org/html/2011.13729v2)

## 对本项目的直接启示

1. **entity attention + pointer 方向是对的**，不是“pointer 不可行”；AlphaStar/DI-star/Neural MMO 都这么做。
2. 我们的 2v2 pointer 失败，主要来自：
   - 自定义 BC 没有真正 BPTT；
   - 动作头只接 pooled embedding，丢了 slot 细节；
   - 4 槽固定任务上 attention 收益低。
3. **AlphaStar 的动作是 auto-regressive 的**：先选 action type，再选 unit，再选 target；我们目前是 8 个并行头。对 NvN，target pointer 更适合 auto-regressive 结构。
4. **league/self-play 是核心**：AlphaStar 从人类 replay 模仿后，靠 league（main/exploiters/PFSP）提升；只对固定脚本 teacher 做 BC/DAgger 上限很低。
5. OpenAI Five 证明纯 self-play PPO 可行，但它是固定 5v5、超大算力；不能直接照搬。
6. SMAC/PyMARL 适合快速做 MARL baseline，但不解决 pointer/变长实体。
7. 评估要像 Melting Pot 一样用**held-out population / 多配置**，不能只看单一 2v2。

## 推荐路线

### 短期（2v2）

- 保留 63% flat + LSTM 作为 anchor/teacher；
- 不再用当前 pointer 替换 2v2；
- 用 63% 模型生成示范/做对手。

### 中期（通用 NvN）

1. **变长 flat + mask + LSTM**：最大 7 槽，支持 1v1..4v4，最接近 63% 配方；
2. 2v2 先对齐 63%，再扩 2v3/3v3；
3. 动作头保留 slot 级特征，不只 pooled embedding；
4. target 用 pointer/auto-regressive，而不是固定 5 类。

### 长期（真正任意 N）

- entity attention + pointer；
- league：main agent + main exploiter + league exploiter + PFSP；
- 参考 mini-AlphaStar/DI-star 的 league 组织，不要照搬算力；
- 按配置（1v1/1v2/2v2/2v3/3v3）分别 50–100 种子评估。

## 一句话

**开源界解决 NvN 的标准答案不是“固定槽 + 更大网络”，而是 entity encoder + attention + LSTM + pointer/auto-regressive target + league self-play。**  
我们当前的问题是训练管线和 2v2 固定槽下的结构错配，不是方向错误。
