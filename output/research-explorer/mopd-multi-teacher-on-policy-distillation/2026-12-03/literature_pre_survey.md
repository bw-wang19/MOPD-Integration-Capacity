# MOPD 文献预调研(30 篇)

- 日期:2026-12-03(2026-12-04 补注)

> **核实状态(2026-12-04)**:本表下方 28 条 arXiv 条目的标题、作者、日期、备注已在 `verified_metadata.md` 中用 arXiv API 的官方返回值重新核对;11 篇全文已抓取并 grep。引用具体数字时以 `verified_metadata.md` 的"逐条论断核实"表为准。本文件保留的是最初的筛选笔记与相关性判断。

| # | 标题 | 作者 | 时间 | 发表 | URL | 相关性 |
|---|---|---|---|---|---|---|
| 1 | MiMo-V2-Flash Technical Report | 小米 MiMo 团队 | 2026-01 | 技术报告 | https://arxiv.org/abs/2601.02780 | MOPD 的提出处:SFT → 领域专才 RL → MOPD |
| 2 | MOPD: Multi-Teacher On-Policy Distillation for Capability Integration in LLM Post-Training | Wenhan Ma 等 13 人 | 2026-06-29 | ICML 2026 | https://arxiv.org/abs/2606.30406 | 规范论文;同源教师是稳定关键;异源大教师导致失稳 |
| 3 | DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence | DeepSeek-AI | 2026-06 | 技术报告 | https://arxiv.org/abs/2606.19348 | >10 专才、全词表反向 KL,用 OPD 取代混合 RL |
| 4 | Solar Open 2 Technical Report | — | 2026-07 | 技术报告 | https://arxiv.org/abs/2607.20062 | 12 专才;每样本单教师,教师计算 O(batch);不加奖励项 |
| 5 | Kwai Keye-VL-2.0 Technical Report | Kwai Keye 团队 | 2026-06 | 技术报告 | https://arxiv.org/abs/2606.10651 | 13 个 RL 领域教师 |
| 6 | On-Policy Distillation(博客) | Kevin Lu、Thinking Machines Lab | 2025-10 | 博客 | https://thinkingmachines.ai/blog/on-policy-distillation/ | 现代单教师 OPD 的起点,DeepSeek-V4 引用 |
| 7 | A Survey of On-Policy Distillation for Large Language Models | — | 2026-04 | arXiv | https://arxiv.org/abs/2604.00626 | 失败模式分类;指出缺少联合扩展框架 |
| 8 | Open-MOPD: Diagnosing and Fixing Capability Imbalance in Multi-Teacher On-Policy Distillation | Gao 等 | 2026-08 | arXiv | https://arxiv.org/abs/2608.19098 | 受控基准(SmolLM3-3B-Base,3 教师,8×A100 可复现,数据公开) |
| 9 | D3-MOPD: Adaptive Dynamic Domain ScheDuling for Efficient Multi-Teacher Distillation | Sun 等 | 2026-08 | arXiv | https://arxiv.org/abs/2608.24987 | 按 KL 差距与下降速度重采样领域 |
| 10 | Nash-MOPD: Optimizing Task Trade-offs in Multi-Teacher On-Policy Distillation | Siyuan Gan, Bo Yang, Linjian Meng, Boyan Wang, Xiaolong Qi, Jing Huo, Yang Gao | 2026-10 | arXiv | https://arxiv.org/abs/2610.26124 | 极小极大领域调度;并非处处胜过固定配比 |
| 11 | Beyond Teacher Assignment: Domain-Normalized Multi-Teacher On-Policy Distillation | — | 2026-09 | arXiv | https://arxiv.org/abs/2609.35347 | MOPD 学生不胜过最佳单专才蒸馏的学生;按 log-ratio 离散度归一化 |
| 12 | Distill What You Trust: Reliability-Aware Multi-Teacher On-Policy Distillation | — | 2026-09 | arXiv | https://arxiv.org/abs/2609.23697 | 无标签 token 级可靠性加权;MultiCap 组合能力基准 |
| 13 | Beyond Policy Discrepancy: Capability-Aware Multi-Teacher On-Policy Distillation | — | 2026-10 | arXiv | https://arxiv.org/abs/2610.26950 | 先合并,再按验证器估计的能力差距调蒸馏强度 |
| 14 | UP-MOPD: Update Projection in Multi-Teacher On-Policy Distillation | Taojie Zhu 等 11 人 | 2026-10 | arXiv | https://arxiv.org/abs/2610.08398 | AdamW 感知的更新投影;含 PCGrad 式 GP-MOPD 基线 |
| 15 | From Gradients to Capabilities: Understanding Multi-Teacher On-Policy Distillation | Siqi Zhu, Suozhi Huang, Kaixuan Zhang, Yuheng Yang, Zhanyang Jin 等 | 2026-10 | arXiv | https://arxiv.org/abs/2610.02179 | 4 教师原始梯度近正交,Adam 使更新趋同;未改变教师数 |
| 16 | A Fisher-Geometric View of Multi-Teacher On-Policy Distillation | Liu Kaiyuan, Zhuang Ziyuan, Ma Haoxuan, Gu Yannian, Song Mingfei, Weng Rongxiang, Ye Jieping | 2026-10 | arXiv | https://arxiv.org/abs/2610.26525 | 同盆地内 MOPD 二阶等价 Fisher 合并;合并 ≥ MOPD |
| 17 | Branch and Consolidate: A Unified Recipe for Multi-Teacher On-Policy Distillation | — | 2026-11 | arXiv | https://arxiv.org/abs/2611.32515 | 专才漂移决定合并 / 蒸馏效果;6 专才;未研究大教师 → 小学生 |
| 18 | Strong Starts, Simple Recipes: Unified Multi-Teacher On-Policy Distillation from Multimodal Specialists | — | 2026-11 | arXiv | https://arxiv.org/abs/2611.34397 | 均匀合并初始化 + 均匀采样 + 全词表反向 KL 就够;测了评测噪声 |
| 19 | Rethinking Self-Distillation for Multi-Teacher Capability Merging | — | 2026-10 | arXiv | https://arxiv.org/abs/2610.04272 | MOPD 相对调好的离线蒸馏无一致优势 |
| 20 | Every Coin Has Two Sides: On the Dual Nature of Generalization in On-Policy Distillation of Large Language Models | Zhaoyi Li 等 16 人 | 2026-08 | arXiv | https://arxiv.org/abs/2608.16647 | 教师影响跨领域扩散,路由无法隔离,产生跷跷板 |
| 21 | The Physics of Multi-Turn Long-Horizon Planning: From Pre-training to Post-training via Single- and Multi-Teacher On-Policy Agentic Distillation | — | 2026-07 | arXiv | https://arxiv.org/abs/2607.24720 | 共享模式可整合;教师冲突时塌缩到单一模式 |
| 22 | Demystifying On-Policy Distillation: Roles, Pathologies, and Regulations | — | 2026-07 | arXiv | https://arxiv.org/abs/2607.13399 | 最强教师反而最差;提出 informativeness 指标 |
| 23 | Student Decisions Also Matter in On-Policy Distillation | — | 2026-12 | arXiv | https://arxiv.org/abs/2612.01081 | 固定 1.7B 学生,教师变大最终变差 |
| 24 | Eliciting Weak-to-Strong Generalization with On-Policy Reverse Distillation | — | 2026-09 | arXiv | https://arxiv.org/abs/2609.08798 | Reasoning Gym 上 4 教师 → 1 学生,候选 1 可借鉴的设置 |
| 25 | Examining the Impact of Data and Training Methods on Emergent and Subliminal Misalignment | — | 2026-05 | arXiv | https://arxiv.org/abs/2605.12798 | 单教师 OPD 下潜意识错位也会传递,强于 SFT |
| 26 | On-policy Distillation as a Backdoor Propagation Channel | — | 2026-11 | arXiv | https://arxiv.org/abs/2611.19207 | 教师后门经 OPD 传播,强于常规蒸馏 |
| 27 | Countdown-Code: A Testbed for Studying The Emergence and Generalization of Reward Hacking in RLVR | — | 2026-03 | arXiv | https://arxiv.org/abs/2603.07084 | 可用于构造会 hack 的专才(候选 2) |
| 28 | Natural Emergent Misalignment from Reward Hacking in Production RL | Anthropic | 2025-11 | arXiv 2511.18397 | https://assets.anthropic.com/m/74342f2c96095771/original/Natural-emergent-misalignment-from-reward-hacking-paper.pdf | RL reward hacking 泛化为错位;蒸馏后在 agent 评测上转移 |
| 29 | One Student, Many Teachers: Multi-Task On-Policy Distillation via Soft-Prompt Privileged Context | — | 2026-07 | arXiv | https://arxiv.org/abs/2607.18293 | 4 教师;承认教师增多可能干扰 |
| 30 | Breaking the Tokenizer Barrier: On-Policy Distillation across Model Families | — | 2026-06 | arXiv | https://arxiv.org/abs/2606.09456 | 跨词表 OPD 代表作(该方向已有 ≥6 篇) |
