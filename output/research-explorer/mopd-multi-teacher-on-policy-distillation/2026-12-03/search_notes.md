# 检索记录:MOPD 方向探索

- 日期:2026-12-03
- 方向:Multi-Teacher On-Policy Distillation (MOPD),LLM 后训练

## 工具状态(影响证据强度)

| 工具 | 状态 |
|---|---|
| WebSearch | 可用,本次所有证据都来自它 |
| WebFetch | 不可用。arxiv.org、huggingface.co、export.arxiv.org、api.semanticscholar.org 全部报 "Unable to verify if domain ... is safe to fetch" |
| Bash(mkdir 运行目录;curl 调 arXiv API 批量取摘要) | 未执行:首次因会话中断无结果;两次因权限请求被中止 |

因此:
- 没有读过任何一篇论文的原文或官方摘要页,所有内容来自搜索结果摘要。搜索摘要由模型生成,具体数字可能有误。
- 运行目录用 Write 直接创建,没有按 skill 约定计算带哈希的 slug,也没有创建 `latest` 软链接。

## 检索维度与查询

| 维度 | 查询 | 主要收获 |
|---|---|---|
| 起源 | MiMo-V2-Flash Multi-Teacher On-Policy Distillation MOPD | MiMo-V2-Flash(2601.02780)提出;MOPD 论文(2606.30406,ICML 2026);后续变体若干 |
| 热点 | "multi-teacher on-policy distillation" arXiv | Uni-MOPD、CA-MOPD、Branch and Consolidate、RDS-MOPD、Latent-MOPD、VLA MOPD |
| 热点 | on-policy distillation LLM 2026 arXiv multiple teachers | Open-MOPD、LS-MOPD、TrustMOPD、DN-MOPD、Every Token、Replay CL、OPD 综述 |
| 热点 | "Nash-MOPD" OR "UP-MOPD" | Nash-MOPD(2610.26124)、UP-MOPD(2610.08398)、P²-MOPD |
| 跨领域 | cross-tokenizer on-policy distillation 2026 | 至少 6 篇单教师跨词表 OPD |
| 开放问题 | OPD failure modes diversity collapse agentic | OPD 综述的失败模式分类;多样性塌缩若干篇 |
| 应用 | DeepSeek-V4 on-policy distillation specialists | DeepSeek-V4(2606.19348):>10 专才、全词表反向 KL |
| 应用 | MOPD agentic multi-turn tool use | Physics of Multi-Turn Planning、Robo-MOPD、ATOD、STI-OPD、ToolOPD |
| 开放问题 | MOPD efficient teacher inference cost | SH-OPD、PromptSD、OmniOPD、Fisher-Geometric |
| 撞车检查 | teachability / stronger teacher worse | 单教师:Demystifying OPD、Rethinking OPD;**未发现沿专才 RL 步数扫描教师的研究** |
| 撞车检查 | MOPD safety / reward hacking propagation | 单教师后门传播(2611.19207、2610.07654)、ROPD;**未发现多教师中单个坏教师跨领域传播的研究** |
| 撞车检查 | MOPD benchmark / reproducibility | Open-MOPD 受控基准;Uni-MOPD 测评测噪声;**未发现专门的复评论文** |
| 撞车检查 | number of teachers / student capacity | **未发现系统改变教师数 K 的研究**;学术最多 6 个教师 |
| 撞车检查 | Fisher-Geometric View | 同盆地内 MOPD ≈ Fisher 合并(二阶),合并 ≥ MOPD |
| 撞车检查 | compositional / cross-domain prompts | TrustMOPD 的 MultiCap、MOPD-Router、Δ-MOPD、Every Coin Has Two Sides |
| 撞车检查 | merging vs MOPD vs drift | Branch and Consolidate 已用"专才漂移"解释合并与蒸馏的优劣;Rethinking Self-Distillation |
| 撞车检查 | reward hacking leaks across domains via OPD | Countdown-Code、School of Reward Hacks、Anthropic natural EM、RM-OPD;**未发现 MOPD 版本** |
| 撞车检查 | specialist RL steps / compute allocation | **未发现**;仅 Motif 3 有专才 RL 奖励曲线 |
| 撞车检查 | per-domain divergence / creative writing | **未发现按领域选散度**;但 B&C 发现前向 KL 掉 46.7 分,EOPD 逐 token 切换 |
| 撞车检查 | "Every Coin Has Two Sides" | 同源教师影响跨领域扩散,路由无法隔离 → 跷跷板 |
| 撞车检查 | 2605.12798 subliminal misalignment | 单教师 OPD 下潜意识错位也会传递,强于 SFT |
| 撞车检查 | many teachers + Reasoning Gym | OPRD(2609.08798)在 Reasoning Gym 上用 4 教师;无 K=8/16 研究 |
| 撞车检查 | "From Gradients to Capabilities" | Qwen3-1.7B、4 教师:原始梯度近正交,Adam 一阶矩使更新趋同;未改变 K |
| 撞车检查 | MOPD "number of teachers" ablation | 再次确认无 K 消融;补充 Kimi K3(9 教师)、Agents-A1(6 教师) |
