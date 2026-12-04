# Paper skeleton

> 写作约定:正文用英文(目标会议),`> 中文批注` 是给你看的,不进入稿件。
> 所有 `[TBD]` 是实验产出后回填的位置。先写死论断,再用实验去证伪——这份骨架的作用是反向约束实验,不是事后解释结果。

---

## Title candidates

1. **How Many Specialists Can One Student Absorb? Integration Capacity in Multi-Teacher On-Policy Distillation**
2. Teacher Count Is the Wrong Variable: Compatibility Structure in Multi-Teacher On-Policy Distillation
3. The Integration Capacity of a Single Student

> 推荐 1:问题具体、可搜索、不承诺结论。2 更锋利,但如果几何假设不成立就没法用。

---

## Abstract (draft)

Multi-teacher on-policy distillation (MOPD) has become a standard way to consolidate domain-specialized RL experts into a single deployable model. Industrial systems now distill from nine to thirteen specialists, yet the research literature has never varied the number of teachers: published studies use three to six and treat the count as an implementation detail. We ask what actually limits how many specialists one student can absorb. Holding the student, the teacher pool, and the training budget fixed, we sweep the number of teachers from 1 to 16 across [TBD] student scales and [TBD] seeds. We find that [TBD: teacher count alone explains X% of the variance in per-domain transfer]. Decomposing the loss into budget dilution, token-share misallocation, and representational interference, we show that [TBD]. We further show that the compatibility structure of the teacher set—measured before any distillation, from task-vector geometry and output-format overlap—predicts which domains will be lost at K=16 with Spearman ρ=[TBD]. These results turn a scaling question into a design rule: [TBD: given a student and a pool of specialists, which subset to distill and how to allocate the token budget].

> 摘要最后写。先确保三段式:现象 → 机制 → 可用预测器。

---

## 1 Introduction

**P1 — MOPD is now infrastructure.**
Post-training pipelines increasingly separate capability *cultivation* from capability *integration*. Domain-specialized RL produces a set of experts; MOPD then distills them into one student on its own rollouts, using dense token-level teacher signals. The recipe has moved from a single paper to production: MiMo-V2-Flash, DeepSeek-V4, GLM-5, Solar Open 2, and Keye-VL-2.0 all consolidate specialists this way, with teacher counts between nine and thirteen.

**P2 — but the count itself is unstudied.**
Every published MOPD study fixes the number of teachers. The canonical paper uses three domains; the largest academic consolidation we are aware of uses six. Industrial reports describe twelve and thirteen teachers but do not isolate the effect of the count. As a result, the field has no answer to a practical question that its own deployments raise: does integration degrade as the pool grows, and if so, what binds first?

**P3 — the existing evidence is contradictory.**
At K=3, integration is already lossy: a controlled benchmark recovers only 35.6% of the available headroom, and another study finds that the mathematics specialist's gain barely transfers. Yet other work reports successful integration whenever teachers share a planning pattern, and catastrophic interference when they do not. These results are hard to reconcile if the number of teachers is the causal variable. They are easy to reconcile if it is not.

**P4 — our hypothesis.**
We argue that teacher count is a proxy. What determines transfer is (i) the *compatibility structure* of the teacher set—how far each specialist has drifted from the shared initialization and at what angles their task vectors sit—and (ii) how the token-level optimization budget is allocated across domains. Two pools with the same K can differ by an order of magnitude in how much they interfere. A study that only sweeps K averages over this structure and therefore cannot see it.

**P5 — contributions.**
1. The first controlled sweep of teacher count (K ∈ {1,2,4,8,16}) with the student, teacher pool, data, and evaluation held fixed.
2. A decomposition of the integration loss into budget dilution, token-share misallocation, and representational interference, using three budget protocols that isolate each term.
3. Evidence that compatibility structure, fixed *before* training from task-vector geometry, explains more of the per-domain transfer than K does.
4. A pre-hoc predictor that identifies, before distillation, which domains will be lost at large K.
5. A design rule for choosing a teacher subset and allocating budget at a given student scale.
6. A zero-training-cost intervention: rescaling each teacher's task vector to the student's reachable displacement budget, θ'_d = θ₀ + α_d(θ_d − θ₀) with α_d = Nη/‖τ_d‖, together with a decomposition of when it recovers capability versus only signal balance.

> P4 是全文的赌注。如果实验显示 K 主导,把 P4 改成"容量上限"版本,贡献 3/4 降级为分析章节;论文仍然成立,但要换标题。

---

## 2 Related work

- **On-policy distillation.** Thinking Machines' formulation; GKD; MiniLLM. Dense token-level supervision on student rollouts.
- **Multi-teacher OPD.** MOPD (Ma et al.); Open-MOPD; DN-MOPD; CA-MOPD; Uni-MOPD; TrustMOPD; Latent-MOPD; Branch and Consolidate.
- **Model merging and task arithmetic.** Task vectors; TIES; Fisher merging. The Fisher-geometric identification of MOPD with merging to second order.
- **Capacity and interference.** Gradient conflict; effective rank; catastrophic forgetting; emergent misalignment under distillation.

> 这一节只写"为什么我们的问题还没被回答",不要逐篇复述。重点是:所有多教师工作都把 K 当超参数固定住。

---

## 3 Problem formulation

### 3.1 Setup

A student policy π_θ is initialized from θ₀. A pool of K specialists {π_{θ_d}} is obtained by running domain-specific RL from the *same* θ₀. For each prompt x with domain label d, the student samples a rollout y ~ π_θ(·|x), and the teacher π_{θ_d} assigns a per-token distribution over y. The student minimizes

    L(θ) = E_{x,d} E_{y~π_θ} [ (1/|y|) Σ_t KL( π_θ(·|y_{<t}) ‖ π_{θ_d}(·|y_{<t}) ) ].

Same-origin initialization is not a convenience: prior work shows that cross-origin teachers destabilize training, and we adopt it as a controlled variable rather than a contribution.

> 这一段要写清楚"同源"是控制变量,不是我们的贡献。否则审稿人会说这是重复 MOPD 论文的发现。

### 3.2 Compatibility structure

For each specialist, define the task vector τ_d = θ_d − θ₀. We characterize a teacher set by:

- **drift** ‖τ_d‖: how far the specialist moved;
- **angle** cos(τ_d, τ_e): whether two specialists require the same direction;
- **subspace overlap**: the effective rank of the span {τ_d};
- **format overlap**: whether two domains admit the same output form (categorical, assigned before training).

### 3.2.1 Displacement budget

Adam displaces the student by roughly η per step, so after N steps ‖θ − θ₀‖ ≲ N·η. A teacher whose task-vector norm exceeds this budget is not reachable under the student's training budget, regardless of semantic compatibility. This yields three predictions: (i) at a fixed student budget, transfer decreases with ‖τ_d‖; (ii) increasing student steps or learning rate should preferentially help large-norm teachers; (iii) K* is governed by max_d ‖τ_d‖ / (N·η), not by K alone.

> 中文批注:这是 MOPD 特有、merging 里没有的机制。merging 是权重平均,模长失配让一方压过另一方;蒸馏里教师不被平均,但学生有位移预算。这一节是全文最有可能成为"新知识"的地方。

> 前提:该机制只在 RL 专才的模长随步数增长、且存在"强度饱和但模长仍增长"的窗口时才能做因果检验。W0 先验证。

> 另:模长与教师强度由同一变量(步数)驱动,正文必须显式讨论这个混淆,并用 T_sat 窗口分离。

**Operational handle.** The displacement budget is directly manipulable in weight space. Define θ'_d = θ₀ + α_d(θ_d − θ₀) with α_d = Nη / ‖τ_d‖. This costs no training and makes the hypothesis testable: if rescaling restores transfer, the budget was binding; if it does not, what was lost is capability rather than reach.

> 中文批注:这就是从 merging 借来的外推/内插技巧。α<1 削弱、α>1 增强。关键是先测 α 的有效区间,再谈迁移。

We fix the compatible/conflicting partition *before* observing any distillation result, using only output format and the task-vector cosine matrix. This is essential: a partition chosen after seeing transfer rates would make the analysis circular.

> 审稿人最可能攻击这一点。正文要明确写"partition is defined a priori",并给出定义脚本的哈希或附录。

### 3.3 Integration capacity

For domain d, define the transfer rate

    τ_d(K) = (S_K,d − S_0,d) / (T_d,d − S_0,d),

where S_K,d is the student's accuracy after distilling K teachers, S_0,d the initial student, and T_d,d the specialist's own accuracy. We define the integration capacity at level c as

    K*(c) = max { K : min_d τ_d(K) ≥ c }.

Reporting the macro average alone hides the phenomenon; the minimum is what binds.

> 这是全文最重要的指标定义。审稿人会问为什么不用平均分——因为跷跷板只有看 min 才看得见。

### 3.4 Budget decomposition

Three protocols at fixed K:

- **P1 (fixed total):** a fixed number of prompts per step, split evenly across K domains. Per-domain budget shrinks as 1/K.
- **P2 (fixed per-domain):** each domain receives a fixed number of prompts per step; the batch grows with K. Removes dilution, at higher compute.
- **P3 (token-balanced):** fixed total, but allocation targets an equal share of *supervised tokens* rather than prompts. Removes the length-driven imbalance.

P1 vs P2 isolates dilution; P1 vs P3 isolates token-share misallocation; whatever remains under both is candidate representational interference, which we then test against the effective rank of per-domain updates.

### 3.5 Pre-hoc predictor

Before any distillation, compute for each domain: task-vector cosine to the pool centroid, log-ratio spread on initial-student rollouts, top-64 token overlap with the student, and response-length disparity. Fit a ridge regression to predict τ_d(16) and evaluate with leave-one-task-out cross-validation.

> 预测器是"方法贡献"的落点。没有它,论文是纯分析。

---

## 4 Experiments

### 4.1 Claims → experiments → figures

| Claim | Experiment | Figure | Decision criterion |
|---|---|---|---|
| C1: transfer degrades with K at fixed geometry | K sweep, 3 seeds | Fig. 1 (τ_d vs K) | worst τ at K=16 drops ≥ 2× noise vs K=4 |
| C2: the loss is driven by token budget, not gradient conflict | P1 vs P2 vs P3 at K=8,16 | Fig. 2 | P3 recovers ≥ 2× noise; P2 and P3 together recover most |
| C3: compatibility structure dominates K | K×geometry 2-factor; G_compat vs G_conflict at K=8; ramp 4→16 | Fig. 3 | geometry effect > K effect at matched compute |
| C4: loss is predictable before training | ridge + LOTO CV | Fig. 4 | Spearman ρ ≥ 0.6 |
| C5: capacity scales with student size | 0.6B / 1.7B / 8B at K=1,4,16 | Table 1 | K*(0.5) increases with student size |
| C6: norm disparity limits transfer at fixed direction | norm-ratio sweep 0.5 / 1 / 2 on a compatible pair | Fig. 5 | τ decreases with \|log norm ratio\| |
| C7: norm matching explains "capability imbalance" | rerun DN-MOPD on a norm-matched pool | Fig. 6 | DN-MOPD gain shrinks |
| C8: rescaling to the student's displacement budget recovers capacity | E2: α-matched teachers under S2, K=4/8/16 | Fig. 7 | ≥50% of the S2→full-budget gap recovered |
| C9: rescaling acts on capability, not only signal weight | E3: 2×2 rescaling × weighting | Fig. 8 | effects additive or one dominates |

### 4.2 Setup details

- 16 tasks from Reasoning Gym, stratified by response length (S/M/L/X). Length stratification is deliberate: token-share misallocation has no room to operate if all tasks are the same length.
- Students: Qwen3-0.6B / 1.7B / 8B base. Specialists branch from the student's SFT checkpoint.
- Expertise gate: each specialist ≥ 80% on its own task, ≥ +40 points over the initial student, and within ±5 points on all other tasks. Runs that fail the gate are excluded and reported.
- Estimator: top-64 intersection reverse KL for the grid; full-vocabulary KL on K ∈ {1,4,16} to validate.
- Evaluation on all 16 tasks regardless of which K were trained, so collateral damage is measurable.

> 专才门槛必须写进正文,不能只放附录。否则"整合失败"会被误读成"专才不行"。

### 4.3 Main results

[TBD] — 图 1–4,表 1。

### 4.4 Ablations

- Uniform vs token-balanced allocation (P1 vs P3).
- Merge initialization vs SFT initialization (control for Uni-MOPD's finding).
- Top-64 vs full-vocabulary estimator.
- 1 vs 3 seeds (report variance, not just mean).

---

## 5 Limitations

1. **Synthetic domains.** Reasoning Gym tasks are procedurally generated and verifiable; they may not capture the length and format diversity of real instruction-following or agentic data.
2. **Same-origin only.** Cross-tokenizer and cross-family teacher pools are out of scope by design; the same-origin constraint is what makes dense token-level KL well-defined.
3. **Student scale.** We study up to 8B; whether K* continues to move at frontier scale is untested.
4. **No accuracy claim.** We do not claim MOPD beats off-policy distillation in accuracy; recent work finds near-identical accuracy at much higher compute. Our question is integration capacity, not efficiency.
5. **Extrapolation validity.** Rescaling with α>1 assumes the specialist's task vector points in a stable direction; on RL trajectories this may fail beyond a narrow range. We report the valid interval rather than assuming it.
6. **Precision.** We keep fp32 master weights and export with an unbiased rounding rule; round-to-nearest bf16 export can discard most per-step updates (arXiv 2610.41073), which would bias both task-vector norms and the measured effect of any rescaling.
7. **Single lab, single framework.** Reproducing on a second stack is left to future work.

> 第 4 条要主动写。Rethinking Self-Distillation 已经是公开的反例,藏着不提会被审稿人抓。

---

## 6 Discussion

- If compatibility dominates: the field should report teacher-set structure alongside K, and industrial pipelines should select subsets rather than add specialists.
- If K dominates: there is a real capacity ceiling, and student scale—not teacher quality—is the lever.
- Either way, the "more teachers is better" default deserves an explicit measurement.

---

## Appendix plan

- A: task list, difficulty settings, verifier details.
- B: specialist training curves and gate outcomes.
- C: exact prompts and answer parsers.
- D: full-vocabulary validation.
- E: per-seed results and noise estimates.
- F: predictor features and coefficients.
- G: compute accounting.

---

## 写作顺序建议

1. §3.1–3.4(定义先写死,实验才有靶子)
2. §4.1 的表(claim → experiment → criterion)
3. §1(等主结果出来再定 P4 的措辞)
4. §2、§5
5. Abstract(最后)
