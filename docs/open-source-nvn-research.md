{
  "content": "The common pattern is entity-set encoding with attention/transformers, an LSTM core, auto-regressive action heads with pointer/attention over entities for variable targets, and population or league self-play for robustness. Open-source availability is uneven: PyMARL/SMAC, Neural MMO, DI-star, Melting Pot, mini-AlphaStar, and AlphaStar Unplugged have public code in the findings; the findings do not show an OpenAI Five code release, and original AlphaStar’s full league-RL code is not listed as open source.\n\n## Architectures and variable-entity handling\n\n- **AlphaStar** takes a list of units and their properties from the raw game interface and applies a transformer torso to the units, a deep LSTM core, an auto-regressive policy head with a pointer network, and a centralized value baseline [2]. Its architecture diagram shows scalar, entity, and spatial encoders feeding a deep LSTM core, with action-type, selected-units, target-unit attention, target-point, delay, and queued heads [1]. The policy is auto-regressive: action type, selected units, target unit, and location are sampled in sequence, and the pointer network handles variable-length unit selections [17]. This is the clearest entity-encoder/attention/pointer-target recipe in the findings.\n\n- **OpenAI Five** controls five heroes with five replicas of the same network, each with its own LSTM hidden state; the observation includes which hero is controlled, so replicas can act differently [3]. The Dota 2 paper describes a 4096-unit LSTM that holds 84% of parameters, while the OpenAI blog describes a single-layer 1024-unit LSTM; the findings do not reconcile the discrepancy [3], [4]. Actions are emitted through independent semantic heads such as delay ticks, action selection, and X/Y coordinates [4]. The findings describe a fixed five-hero structure, not an entity-set encoder.\n\n- **Neural MMO** represents observations as a set of entities, each with a set of attributes; embedding layers map attributes, soft attention aggregates attributes into entity embeddings, and a second attentional layer aggregates entities into a flat observation [5]. The action decoder embeds candidate action arguments, compares them with the hidden state via an attentional function, and samples a hard attention choice over arguments, handling variable-length action arguments [5]. Neural MMO 2.0’s architecture table lists linear encoders for discrete/continuous attributes, a linear object encoder, self-attention over agent objects, a conv/pool tile encoder, a 64-unit LSTM, and a key-value decoder using state-argument vector similarity [6].\n\n- **SMAC/PyMARL** is a benchmark-and-algorithm framework rather than a single architecture. SMAC provides 14 cooperative micromanagement combat scenarios with partial observability and high-dimensional inputs; PyMARL implements IQL, VDN, QMIX, QTRAN, and COMA in PyTorch and uses SMAC as its environment [7], [27]. QMIX is a monotonic value-factorization method for cooperative MARL [7]. The findings do not detail entity encoders or pointer heads for these methods.\n\n- **DI-star** is an AlphaStar-style StarCraft II platform with distributed coordinator, learner, actor, and league-manager components [10]. Its network uses observation encoders including an entity encoder with multi-modal entity features and a Transformer module for entity relationships, an LSTM for temporal processing, and action heads including a sequential multi-unit selection protocol plus delay and queued auxiliary heads [26].\n\n- **Melting Pot** is not a single architecture but a suite of N-player partially observable general-sum Markov-game substrates, with asymmetric roles and role-specific observation/action spaces [11], [12]. Its baseline agents use a two-layer convNet, a two-layer 64-unit MLP, an LSTM, linear policy/baseline layers, and PopArt; OPRE adds a hierarchical policy, ACB adds a contrastive predictive coding auxiliary loss, and V-MPO differs mainly in the loss [25].\n\n## Training recipes\n\n- **AlphaStar** first imitates human replays, then improves with RL and a league that extends fictitious self-play: main agents try to win, main exploiters target current main agents, and league exploiters search the whole league for blind spots, with prioritized fictitious self-play weighting opponents by win rate [16], [24]. AlphaStar Final was trained in a fully automated league starting from supervised agents and played all three races under camera and action-rate limits [24]. TStarBot-X, an open-source AlphaStar-style study, uses one main agent, two main exploiters, and two league exploiters under much smaller compute, starting from imitation of 309,571 Zerg-vs-Zerg replays [18].\n\n- **OpenAI Five** trains purely by self-play with a scaled-up PPO, running on 256 GPUs and 128,000 CPU cores and playing 180 years of games per day, with no human data [4].\n\n- **Neural MMO** v1.3 released pretrained policies, distributed training code, and scalable infrastructure [5]. Neural MMO 2.0 baselines use CleanRL’s PPO, the PettingZoo ParallelEnv API, and PufferLib for multi-agent vectorization, with procedurally generated maps and 128 agents in the standard setting [29].\n\n- **SMAC/PyMARL** supplies implementations of IQL, VDN, QMIX, QTRAN, and COMA, and SMAC supplies the cooperative combat scenarios used to compare them [7], [27], [28].\n\n- **DI-star**’s small-scale recipe follows AlphaStar: supervised training on limited human replays, then self-play RL on a single race/map, with LSTM trajectory training and a remote coordinator/learner/replay-actor pipeline [9]. Its distributed RL entry points support league self-play, coordinator, learner, and actor roles [8]. The project reports pretrained supervised and RL models up to Master/Grandmaster level [10].\n\n- **Melting Pot** trains a focal population on a substrate and evaluates it zero-shot in scenarios where the focal players face a held-out background population; resident mode has more focal players, visitor mode has more background players, and the primary metric is focal per-capita return [11], [12]. This is population-based evaluation, not the same as AlphaStar-style league self-play in the findings. The reported baselines are ACB, V-MPO, and OPRE, with the same convNet/LSTM backbone and PopArt value normalization [25].\n\n## Open-source code\n\n- **PyMARL:** `https://github.com/oxwhirl/pymarl`, Apache 2.0, PyTorch, includes QMIX, COMA, VDN, IQL, and QTRAN [27].\n- **SMAC:** `https://github.com/oxwhirl/smac` [28].\n- **Neural MMO:** released as free and open-source software under the MIT license, with a pip package and containerized setup including baselines [29]; v1.3 also released pretrained policies and distributed training code [5].\n- **DI-star:** `https://github.com/opendilab/DI-star`, Apache 2.0, with large-scale distributed training and league self-play entry points [8].\n- **Melting Pot:** `https://github.com/google-deepmind/meltingpot`, available as the `dm-meltingpot` PyPI package [14]. Open-source versions of its algorithms are based on RLlib and Stable Baselines3, but the reported ACB, V-MPO, and OPRE versions were not made available, and the code for the reported results was not released [13].\n- **mini-AlphaStar:** `https://github.com/liuruoze/mini-AlphaStar`, a PyTorch mini-scale reproduction with architecture, supervised learning, RL, and multi-agent league-training packages [20]; its paper describes main players, main exploiters, league exploiters, and PFSP [15].\n- **AlphaStar Unplugged:** `https://github.com/google-deepmind/alphastar`, open-sourcing architecture, data pipeline, dataset generation scripts, and a supervised-learning agent [22], [21].\n- **Original AlphaStar:** the StarCraft II environment was open-sourced as PySC2, and the Nature paper released pseudocode for supervised learning, RL, and multi-agent learning plus detailed architecture and hyper-parameters in supplementary data [19], [23]. The findings do not list a full original league-RL code release.\n- **TStarBot-X:** reports that all code and resources, including trained model parameters, are publicly accessible, but the findings omit the repository URL [18].\n- **OpenAI Five:** the findings describe the system but do not mention an open-source code release [3], [4].\n\n## Evidence gaps\n\nThe findings do not specify an OpenAI Five code repository, a direct Neural MMO GitHub URL, or the TStarBot-X repository URL. They also do not give SMAC/PyMARL architecture details beyond the algorithm list, and they do not describe league self-play for SMAC/PyMARL or Neural MMO. Melting Pot’s reported ACB/V-MPO/OPRE implementations are explicitly not open-sourced in the findings, even though the environment and other baselines are.\n\n## Sources\n\n[1] https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf  \n[2] https://deepmind.google/blog/alphastar-mastering-the-real-time-strategy-game-starcraft-ii  \n[3] https://cdn.openai.com/dota-2.pdf  \n[4] https://openai.com/index/openai-five  \n[5] https://aamas.csc.liv.ac.uk/Proceedings/aamas2020/pdfs/p2020.pdf  \n[6] https://arxiv.org/html/2110.07594  \n[7] http://jmlr.org/papers/volume21/20-081/20-081.pdf  \n[8] https://github.com/opendilab/DI-star  \n[9] https://github.com/opendilab/DI-star/blob/main/docs/guidance_to_small_scale_training.md  \n[10] https://deepwiki.com/opendilab/DI-star  \n[11] https://arxiv.org/html/2211.13746v6  \n[12] https://www.alphaxiv.org/abs/2211.13746  \n[13] https://arxiv.org/html/2503.14576v2  \n[14] https://github.com/google-deepmind/meltingpot  \n[15] https://arxiv.org/html/2104.06890v2  \n[16] https://proceedings.mlr.press/v139/wang21v/wang21v.pdf  \n[17] https://cyk1337.github.io/notes/2019/07/21/RL/DRL/Decipher-AlphaStar-on-StarCraft-II  \n[18] https://arxiv.org/html/2011.13729v2  \n[19] https://www.nature.com/articles/s41586-019-1724-z  \n[20] https://github.com/liuruoze/mini-AlphaStar  \n[21] https://github.com/google-deepmind/alphastar/blob/master/alphastar/unplugged/README.md  \n[22] https://arxiv.org/pdf/2308.03526  \n[23] https://deepmind.google/blog/deepmind-and-blizzard-open-starcraft-ii-as-an-ai-research-environment  \n[24] https://deepmind.google/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning  \n[25] https://ar5iv.labs.arxiv.org/html/2211.13746  \n[26] https://arxiv.org/html/2507.15618v1  \n[27] https://github.com/oxwhirl/pymarl  \n[28] https://github.com/oxwhirl/smac  \n[29] https://proceedings.neurips.cc/paper_files/paper/2023/file/9ca22870ae0ba55ee50ce3e2d269e5de-Paper-Datasets_and_Benchmarks.pdf",
  "sources": [
    {
      "url": "https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf",
      "title": "Grandmaster level in StarCraft II using multi-agent ...",
      "favicon": "http://storage.googleapis.com/favicon.ico"
    },
    {
      "url": "https://deepmind.google/blog/alphastar-mastering-the-real-time-strategy-game-starcraft-ii",
      "title": "AlphaStar: Mastering the real-time strategy game StarCraft II — Google DeepMind",
      "favicon": "https://storage.googleapis.com/gdm-deepmind-com-prod-public/icons/google_deepmind_32dp.ico"
    },
    {
      "url": "https://cdn.openai.com/dota-2.pdf",
      "title": "Dota 2 with Large Scale Deep Reinforcement Learning",
      "favicon": null
    },
    {
      "url": "https://openai.com/index/openai-five",
      "title": "OpenAI Five",
      "favicon": "https://openai.com/favicon.svg"
    },
    {
      "url": "https://aamas.csc.liv.ac.uk/Proceedings/aamas2020/pdfs/p2020.pdf",
      "title": "Neural MMO v1.3: A Massively Multiagent Game Environment for ...",
      "favicon": "https://aamas.csc.liv.ac.uk/favicon.ico"
    },
    {
      "url": "https://arxiv.org/html/2110.07594",
      "title": "The Neural MMO Platform for Massively Multiagent Research",
      "favicon": "https://arxiv.org/static/browse/0.3.4/images/icons/favicon-32x32.png"
    },
    {
      "url": "http://jmlr.org/papers/volume21/20-081/20-081.pdf",
      "title": "Monotonic Value Function Factorisation for Deep Multi- ...",
      "favicon": "https://www.jmlr.org/img/favicon.ico"
    },
    {
      "url": "https://github.com/opendilab/DI-star",
      "title": "GitHub - opendilab/DI-star: An artificial intelligence platform for the StarCraft II with large-scale distributed training and grand-master agents. · GitHub",
      "favicon": "https://github.githubassets.com/favicons/favicon.png"
    },
    {
      "url": "https://deepwiki.com/opendilab/DI-star",
      "title": "opendilab/DI-star - DeepWiki",
      "favicon": "https://deepwiki.com/favicon.ico"
    },
    {
      "url": "https://proceedings.mlr.press/v139/wang21v/wang21v.pdf",
      "title": "SCC: an Efficient Deep Reinforcement Learning Agent Mastering ...",
      "favicon": "https://proceedings.mlr.press/v70/assets/images/favicon-pmlr.ico"
    },
    {
      "url": "https://arxiv.org/html/2011.13729v2",
      "title": "TStarBot-X: An Open-Sourced and Comprehensive Study for Efficient League Training in StarCraft II Full Game",
      "favicon": "https://arxiv.org/static/browse/0.3.4/images/icons/favicon-32x32.png"
    },
    {
      "url": "https://github.com/opendilab/DI-star/blob/main/docs/guidance_to_small_scale_training.md",
      "title": "DI-star/docs/guidance_to_small_scale_training.md at main · opendilab/DI-star · GitHub",
      "favicon": "https://github.githubassets.com/favicons/favicon.png"
    },
    {
      "url": "https://deepmind.google/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning",
      "title": "AlphaStar: Grandmaster level in StarCraft II using multi-agent reinforcement learning — Google DeepMind",
      "favicon": "https://storage.googleapis.com/gdm-deepmind-com-prod-public/icons/google_deepmind_32dp.ico"
    },
    {
      "url": "https://www.alphaxiv.org/abs/2211.13746",
      "title": "Melting Pot 2.0 | alphaXiv",
      "favicon": "https://www.alphaxiv.org/favicon.ico"
    },
    {
      "url": "https://arxiv.org/html/2211.13746v6",
      "title": "Melting Pot 2.0",
      "favicon": "https://arxiv.org/static/browse/0.3.4/images/icons/favicon-32x32.png"
    },
    {
      "url": "https://github.com/google-deepmind/meltingpot",
      "title": "GitHub - google-deepmind/meltingpot: A suite of test scenarios for multi-agent reinforcement learning. · GitHub",
      "favicon": "https://github.githubassets.com/favicons/favicon.png"
    },
    {
      "url": "https://arxiv.org/html/2503.14576v2",
      "title": "SocialJax: An Evaluation Suite for Multi-agent Reinforcement Learning in Sequential Social Dilemmas",
      "favicon": "https://arxiv.org/static/browse/0.3.4/images/icons/favicon-32x32.png"
    },
    {
      "url": "https://arxiv.org/html/2104.06890v2",
      "title": "An Introduction of mini-AlphaStar",
      "favicon": "https://arxiv.org/static/browse/0.3.4/images/icons/favicon-32x32.png"
    },
    {
      "url": "https://cyk1337.github.io/notes/2019/07/21/RL/DRL/Decipher-AlphaStar-on-StarCraft-II",
      "title": "Deciphering AlphaStar on StarCraft II | The Gradient",
      "favicon": null
    },
    {
      "url": "https://github.com/google-deepmind/alphastar",
      "title": "GitHub - google-deepmind/alphastar · GitHub",
      "favicon": "https://github.githubassets.com/favicons/favicon.png"
    },
    {
      "url": "https://www.nature.com/articles/s41586-019-1724-z",
      "title": "Grandmaster level in StarCraft II using multi-agent reinforcement learning | Nature",
      "favicon": "https://www.nature.com/oscar-static/images/favicons/nature/favicon-48x48-b52890008c.png"
    },
    {
      "url": "https://github.com/liuruoze/mini-AlphaStar",
      "title": "GitHub - liuruoze/mini-AlphaStar: (JAIR'2022) A mini-scale reproduction code of the AlphaStar program. Note: the original AlphaStar is the AI proposed by DeepMind to play StarCraft II. JAIR = Journal of Artificial Intelligence Research. · GitHub",
      "favicon": "https://github.githubassets.com/favicons/favicon.png"
    },
    {
      "url": "https://github.com/google-deepmind/alphastar/blob/master/alphastar/unplugged/README.md",
      "title": "alphastar/alphastar/unplugged/README.md at main · google-deepmind/alphastar · GitHub",
      "favicon": "https://github.githubassets.com/favicons/favicon.png"
    },
    {
      "url": "https://arxiv.org/pdf/2308.03526",
      "title": "AlphaStar Unplugged: Large-Scale Offline Reinforcement Learning",
      "favicon": "https://arxiv.org/static/browse/0.3.4/images/icons/favicon-32x32.png"
    },
    {
      "url": "https://deepmind.google/blog/deepmind-and-blizzard-open-starcraft-ii-as-an-ai-research-environment",
      "title": "DeepMind and Blizzard open StarCraft II as an AI research environment — Google DeepMind",
      "favicon": "https://storage.googleapis.com/gdm-deepmind-com-prod-public/icons/google_deepmind_32dp.ico"
    },
    {
      "url": "https://ar5iv.labs.arxiv.org/html/2211.13746",
      "title": "[2211.13746] Melting Pot 2.0",
      "favicon": "https://ar5iv.labs.arxiv.org/favicon.ico"
    },
    {
      "url": "https://arxiv.org/html/2507.15618v1",
      "title": "TacticCraft: Natural Language-Driven Tactical Adaptation for StarCraft II",
      "favicon": "https://arxiv.org/static/browse/0.3.4/images/icons/favicon-32x32.png"
    },
    {
      "url": "https://github.com/oxwhirl/pymarl",
      "title": "GitHub - oxwhirl/pymarl: Python Multi-Agent Reinforcement Learning framework · GitHub",
      "favicon": "https://github.githubassets.com/favicons/favicon.png"
    },
    {
      "url": "https://github.com/oxwhirl/smac",
      "title": "GitHub - oxwhirl/smac: SMAC: The StarCraft Multi-Agent Challenge · GitHub",
      "favicon": "https://github.githubassets.com/favicons/favicon.png"
    },
    {
      "url": "https://proceedings.neurips.cc/paper_files/paper/2023/file/9ca22870ae0ba55ee50ce3e2d269e5de-Paper-Datasets_and_Benchmarks.pdf",
      "title": "[PDF] Neural MMO 2.0: A Massively Multi-task Addition to ... - NeurIPS",
      "favicon": "https://proceedings.neurips.cc/favicon.ico"
    }
  ],
  "status": "completed",
  "created_at": "2026-11-16T07:06:15.887055+00:00",
  "response_time": 108.11,
  "request_id": "67f456bc-cae5-442a-9f09-d45cf17dc92b"
}
