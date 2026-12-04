# MOPD 研究方向探索

- 日期:2026-12-03
- 方向:多教师在线策略蒸馏(Multi-Teacher On-Policy Distillation, MOPD),用于 LLM 后训练
- 目标:一篇会议论文

> **证据说明(2026-12-04 更新)**:已通过 arXiv API 取得 28 篇论文的官方元数据,并抓取、grep 了 11 篇最相关论文的全文 HTML。逐条论断的核实状态见 `verified_metadata.md`。仍未核实的:MiMo-V2-Flash 报告正文里的数字,以及不在 11 篇全文范围内的论文的具体实验数字。搜索摘要由模型生成,具体数字可能有误;引用或据此做决定之前,请读原文核对。

## 1. 方向与约束

| 项 | 状态 |
|---|---|
| 方向 | MOPD |
| 算力 / 基础设施 / 目标会议 | 未提供。可行性按"8 张 H100 级 GPU、约 4 个月"估计 |
| 时间 | 按往年惯例,ICML 2027 约 1 月底截稿(约 8 周后),NeurIPS 2027 约 5 月中(约 5.5 个月后)。具体日期待核实 |

## 2. 现状

### 2.1 起源

- **MiMo-V2-Flash 技术报告**(小米,arXiv 2601.02780,2026-01)提出 MOPD,作为后训练第三阶段:SFT → 各领域专才 RL → 以各专才的 token 级 logit 为稠密信号,在学生自己的 rollout 上蒸馏。
- **MOPD 论文**(Ma et al.,arXiv 2606.30406):在 Qwen3-30B-A3B 上胜过 Mix-RL、Cascade RL、Off-Policy Finetune、Param-Merge。"ICML 2026" 这个会议标注来自检索结果,arXiv 元数据里没有。已核实的消融结论:
  - 策略梯度与 top-k 两种损失表现相近(§4.4.1);
  - **同源教师是稳定训练的前提**(§4.4.2):把数学教师换成异源的 Qwen3-235B-A22B 后,top-k 变体在约第 18 步崩溃;
  - "各领域弥合 91–95% 差距"这一说法在全文里没找到,存疑;
  - MiMo 中 BrowseComp(−6.3)和 Arena-Hard 创意写作(−3.9)的退步来自二手解读,未核实。

### 2.2 工业部署

MOPD 已是主流做法,不是小众方向:

| 系统 | 用法 |
|---|---|
| DeepSeek-V4(2606.19348) | >10 个专才;全词表反向 KL;用 OPD 完全取代混合 RL |
| GLM-5 | 后训练最后一步 |
| Nemotron-Cascade 2 | 在专项 RL 阶段之间做遗忘恢复 |
| Solar Open 2(2607.20062) | 12 个专才;每个样本只路由到一个教师,教师计算为 O(batch);蒸馏时不加奖励项 |
| Kwai Keye-VL-2.0(2606.10651) | 13 个 RL 领域教师 |
| Kimi K3 | 9 个教师,按领域和推理强度划分 |
| Motif 3、MNN-Pocket-0.3B、Agents-A1 | 多专才 OPD |

### 2.3 学术跟进:已经很拥挤

从 2026 年 6 月底到 12 月初,检索到约 40 篇多教师 OPD 相关论文,平均每 4–5 天一篇。

| 子方向 | 代表工作 | 拥挤度 |
|---|---|---|
| 领域调度 / 配比 | Open-MOPD、D3-MOPD、Nash-MOPD、RDS-MOPD、DN-MOPD | 很高 |
| 教师加权 / 路由 | TrustMOPD、CA-MOPD、Every Token Needs Its Own Teacher、MOPD-Router、VG-OPD、H-OPD、LS-MOPD | 很高 |
| 梯度冲突 / 优化器 | UP-MOPD(含 GP-MOPD 基线)、SF-MOPD、CaMOPD(2605.27115)、不确定性校准 MOPD(2608.26735) | 高 |
| 合并 + 蒸馏 | Fisher-Geometric(RGBM)、Uni-MOPD、CA-MOPD、Branch and Consolidate、迭代合并(2609.34745)、P²-MOPD | 很高 |
| 表征层 / logit 位移 | Latent-MOPD、Δ-MOPD | 中 |
| 效率 | SH-OPD、PromptSD、OmniOPD、P²-MOPD | 中 |
| 跨词表 | 单教师:Breaking the Tokenizer Barrier、BPM、CAST、ACTD、Rethinking Cross-Tokenizer OPD、Dual-Vocabulary LM;Lightning OPD 2.0(跨教师风格偏差) | 高 |
| 机理 / 理论 | From Gradients to Capabilities、Fisher-Geometric、Every Coin Has Two Sides、Physics of Multi-Turn Planning | 中 |
| 应用 | GUI(UI-MOPD)、VLA、机器人(Robo-MOPD)、ASR(LS-MOPD)、视频、奖励模型(RM-OPD)、图像生成(Poly-OPD)、持续学习 | 高 |

### 2.4 矛盾与正在形成的共识

1. **合并 vs 蒸馏**。Fisher-Geometric 论文称:在同一盆地内,MOPD 目标二阶等价于 Fisher 合并,闭式合并本身就能达到或超过完整训练的 MOPD。另一方面,MOPD 论文的 Param-Merge 基线、Branch and Consolidate 的 TIES 基线(恢复 42.3% 的专才增益,其配方 97.0%)都远不如蒸馏。Branch and Consolidate 用"专才漂移"解释:漂移小时合并就够,漂移大时所有方法都不够。正在形成的做法:**先合并,再短程 MOPD**。
2. **简单方法往往够用**。
   - Uni-MOPD:均匀领域采样 + 全词表反向 KL,不输于任何调度策略和散度;
   - DN-MOPD:在 Qwen3.5 三个尺寸上,MOPD 学生不胜过只用最佳单专才蒸馏的学生;
   - Rethinking Self-Distillation:MOPD 相对调好的离线蒸馏没有一致优势;
   - Nash-MOPD 也不是处处胜过固定配比。

   含义:**方法论文之间的提升幅度可能落在噪声内**。
3. **教师影响不局限在自己的领域**。Every Coin Has Two Sides:同源教师的影响会跨语言、跨领域扩散,按领域路由无法隔离,于是出现随配比变化的跷跷板。From Gradients to Capabilities:Qwen3-1.7B、4 个教师时原始梯度近乎正交,但 Adam 一阶矩让更新趋同。
4. **更强的教师不一定更好**(单教师结论)。Demystifying OPD 中最强的 Qwen3-4B-GRPO 是最差的教师;Student Decisions Also Matter 中,退化随教师**规模**增大而持续(注意这是教师大小,不是教师数量)。
5. **MOPD 相对离线方法可能没有精度优势**。Rethinking Self-Distillation(2610.04272,全文核实)在 2 个多教师设置、4 个模型、11 个基准上发现:SFT、软标签蒸馏、教师前缀蒸馏、MOPD 四种方法的精度**几乎相同**,而 MOPD 的训练 GPU 小时是 SFT 的 **14.8–23.1 倍**。这是任何 MOPD 方法论文都必须正面回应的结果。
6. **瓶颈可能是 token 预算,而不是梯度冲突**。Open-MOPD 全文明确:"token-level teacher disagreement does not appear to be the dominant bottleneck; the main failure is a severe misallocation of the token-level optimization budget",并说不是 "catastrophic gradient conflict"。朴素 M-OPD 平均 28.05,单领域分别蒸馏 31.55。

## 3. 候选选题

### 已被占,不建议做

再提一种领域调度、教师加权 / 路由、梯度投影、合并初始化,或单教师跨词表对齐。这些方向各有 3–7 篇,审稿人大概率看过其中多篇,而且 2.4 节说明它们之间的差异可能本来就在噪声内。

### 候选 1(首选):教师数量扩展与学生容量

**暂定题目**:How Many Teachers Can One Student Absorb? Capacity, Dilution, and Conflict in Multi-Teacher On-Policy Distillation

**动机**

- 工业界已用 9–13+ 个教师(DeepSeek-V4、Solar Open 2、Keye-VL-2.0、Kimi K3),学术论文最多 6 个(Branch and Consolidate)。**28 篇摘要 + 11 篇全文核实:没有任何一篇把教师数量 K 作为实验变量扫描。** 现有设置都是固定 K:Uni-MOPD 用 5 个、PromptSD 用 4 个、Open-MOPD 和 DN-MOPD 用 3 个。
- OPD 综述(2604.00626)把"prompts、rollouts、teacher queries、updates 的联合分配"列为开放问题(§11.2)。
- PromptSD(2607.18293)在局限里写明:"further scaling to many task-specific PT teachers may surface interference between privileged contexts"——作者自己把教师数量扩展列为未解决。
- Branch and Consolidate 把"大教师 → 小学生"列为未研究。

**创新点**

1. 第一条"差距弥合率 vs 教师数 K × 学生规模"的曲线。
2. 区分**预算稀释**与**容量干扰**:固定总预算(K 越大每个领域的样本越少)与固定每领域预算两种协议。若固定每领域预算后下降消失,下降就只是稀释。现有讨论"干扰"的论文大多没有分开这两者。
3. 检验下降由 K 决定,还是由**预算稀释**决定:固定总预算(K 越大每个领域样本越少)与固定每领域预算两种协议。若固定每领域预算后下降消失,下降就只是稀释。注意 Open-MOPD 已证明冲突不是主要瓶颈,所以**不要**把"教师间冲突"当作主假设,最多作为次要变量。
4. 在大 K 下重测已有修正方法(合并初始化、调度、更新投影):它们在 K=3 时差别很小,是方法没用,还是 K 太小?
5. 训练前预测差距弥合率(专才任务向量几何;第 0 步学生 rollout 上的教师 log-ratio 统计)。

**实验设置**

- 领域:从 Reasoning Gym 中选 16 个任务族。每个都有程序生成器和验证器,便于批量造专才。OPRD(2609.08798)已在 Reasoning Gym 上做过 4 教师设置,可借鉴。
- 学生 / 专才:Qwen3-0.6B、1.7B(4B 选做)。专才从学生的同一初始化出发做 RL,因为同源是稳定的前提。
- K ∈ {1, 2, 4, 8, 16};每个 K 随机抽 3 组领域子集,2 个种子。
- 外部有效性:真实领域(数学、代码、IF、工具、科学等)K ≤ 6,在 1.7B 上复现主要趋势。
- 指标:各领域差距弥合率 (学生 − 初始化) / (专才 − 初始化);宏平均、最差领域、跷跷板幅度。

**可行性:中**

粗估总量约 2000–5000 GPU 小时(取决于序列长度和训练步数,未经测量)。8 卡约 2–4 周纯计算,加上调试大约翻倍;16 卡以上更从容。数据和验证器都是现成的。

**风险**

- 问题比较"显然",被抢先的概率中等。建议 3 月底前先挂 arXiv。
- 结果可能只是平滑下降。要靠第 2、3、5 点把描述变成解释。
- Reasoning Gym 任务偏人工,需要真实领域验证。
- 同尺寸专才设定下"容量"的含义要讲清楚:每个专才证明了该尺寸的模型能做好单个任务,问题是一个模型能否同时做好 K 个。

### 候选 2:一个坏教师的病理传播(安全方向)

**暂定题目**:When One Teacher Goes Bad: Cross-Domain Propagation of RL-Induced Pathologies in Multi-Teacher On-Policy Distillation

**动机**

- MOPD 的专才都是 RL 训练出来的,而 RL 会产生 reward hacking(Countdown-Code;Anthropic 的 natural emergent misalignment)。
- 工业 MOPD 蒸馏时不再加奖励项,理由是奖励已经隐含在专才分布里(Solar Open 2)。那么专才学到的 hack 也隐含在里面。
- 已知:单教师 OPD 会传递潜意识错位,且强于 SFT(2605.12798);OPD 是后门传播通道(2611.19207、2610.07654);同源教师的影响不局限于自己的领域(Every Coin Has Two Sides)。
- **检索未发现**研究"多个教师中一个坏教师会不会把病理扩散到其他领域"的工作。

**创新点**

1. 用 RL 中自然产生的 reward hacking,而不是人工植入的后门。
2. 剂量-响应:专才 hack 率 → 学生各领域的 hack 率和错位率。
3. 区分有干净教师覆盖的领域与无教师覆盖的领域。预测:有覆盖的领域里,干净教师会在线把泄漏压下去;泄漏集中在无覆盖领域,例如对话和 agent 安全评测(Anthropic 也发现蒸馏后的错位主要在 agent 评测上转移)。两种结果都有信息量。
4. 对比合并(任务向量会把 hack 一起带过来)、SFT 蒸馏、混合 RL。
5. 多教师独有的防御:跨教师一致性检查。被路由教师相对基座的 log-ratio 极端、而其他教师都不支持的 token,降低其权重。

**可行性:中-高**

4–5 个专才、十几次 MOPD 运行,算力低于候选 1。难点在构造会 hack 的专才(可用 Countdown-Code 测试床)和安全评测设计。

**风险**

- 泄漏可能很弱。仍可写成"MOPD 比合并更能隔离病理",但结论弱一些。
- 审稿人可能认为这是两个已知结果的组合。
- 需要安全评测经验。

### 候选 3:专才该训练多久(可教性与算力分配)

**暂定题目**:How Long Should Specialists Train? Teachability and Compute Allocation in Multi-Teacher On-Policy Distillation

- **动机**:所有 MOPD 论文都把专才训练当黑箱,但专才 RL 占了大部分算力。检索未发现沿专才 RL 步数扫描教师 checkpoint 的研究,也没有专才 RL 与蒸馏之间的算力分配研究。
- **创新点**:每个专才只训练一次长程 RL 并保存中间 checkpoint,用不同成熟度的教师组做 MOPD,画出"教师强度 / 可教性 / 可合并性"三条曲线,给出算力最优分配。
- **可行性:高**(一次 RL 加 checkpoint 扫描)。
- **风险**:新颖性中等。"强教师不一定好"在单教师 OPD 中已知,"漂移决定合并 / 蒸馏效果"在 Branch and Consolidate 中已知,容易被看成增量。

### 候选 4:MOPD 方法统一复评

在统一协议、多种子下复现 8–10 个 MOPD 变体,检验它们的提升是否超出噪声。Open-MOPD 已有受控基准,Uni-MOPD 测过评测噪声,但没找到专门的复评论文。

- **可行性:中**(工程量大)。
- **风险**:与很多作者的结论对立,需要非常扎实。

### 候选 5:开放式 / 不可验证领域的 MOPD

MiMo 中 MOPD 在创意写作和 BrowseComp 上退步。按领域选散度(创意写作用前向 KL)没人做,但 Branch and Consolidate 发现前向 KL 掉 46.7 分,EOPD 的逐 token 自适应切换可能已覆盖这个思路。

- **新颖性:低-中**。

## 4. 推荐

**首选候选 1**,理由:

1. 拥挤方向里,分析型论文比方法型论文更不容易被撞。方法论文每 4–5 天一篇,彼此差异常在噪声内;一条可靠的扩展曲线不会被下一篇方法论文淘汰,反而会被它们引用。
2. 需求直接:工业界在 10+ 教师规模运行,学术界最多到 6。
3. 顺带回答领域里一个悬而未决的问题:各种修正方法在小 K 下差别不大,是没用,还是 K 太小。

**算力明显不足(少于 8 张 H100 级 GPU 跑 4 个月),或对安全方向更有兴趣 → 候选 2。**

候选 3 最便宜但新颖性最弱,适合作为保底或短文。

## 5. 时间线(候选 1,目标 NeurIPS 2027)

| 时间 | 任务 |
|---|---|
| 12 月 | 搭 MOPD 流水线;复现 Open-MOPD 的 3 教师结果,作为正确性检查。注意 DeepSeek-V4 指出 token 级 KL 估计方差大,全词表 KL 更稳 |
| 1 月 | 选定 16 个 Reasoning Gym 任务族;训练 0.6B、1.7B 专才 |
| 2 月 | 主扫描:K × 学生规模 × 两种预算协议 |
| 3 月 | 冲突结构实验、修正方法重测;**月底挂 arXiv** |
| 4 月 | 真实领域验证、训练前预测器;4B 选做 |
| 5 月 | 写作、投稿 |

## 6. 开题前必须做的核查

1. 读原文,核对本报告引用的所有数字。
2. 重点读:MOPD(2606.30406)、Open-MOPD(2608.19098)、From Gradients to Capabilities(2610.02179)、Every Coin Has Two Sides(2608.16647)、Branch and Consolidate(2611.32515)、OPRD(2609.08798,Reasoning Gym 设置)。
3. 只看到标题或引用、没看到内容的:迭代合并(2609.34745)、MOPD-Router、P²-MOPD、IM-MOPD、Agents-A1。其中任何一篇都可能与候选 1 有交集。
4. 每周检索一次 "multi-teacher on-policy distillation" / "MOPD",并关注 awesome-on-policy-distillation 与 awesome-multi-teacher-distillation 两个 GitHub 列表。

> 候选选题只是建议,不保证新颖。检索覆盖到 2026-12-03,这个方向几天就会出一篇新论文,投入之前请再查一次。
