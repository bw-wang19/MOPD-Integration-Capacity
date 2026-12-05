# MOPD 整合容量研究:交付物索引

- 日期:2026-12-04
- 方向:多教师在线策略蒸馏(MOPD)中,**一个学生能吸收多少个专才**
- 目标:NeurIPS 2027(3 月底前挂 arXiv)

## 文件地图

| 文件 | 作用 | 状态 |
|---|---|---|
| `research_exploration.md` | 方向探索、5 个候选、推荐理由 | 已按全文核实结果修订 |
| `verified_metadata.md` | 28 篇论文的 arXiv 官方元数据 + 18 条论断逐条核实 | 已完成 |
| `literature_pre_survey.md` | 最初的 30 篇筛选笔记(保留相关性判断) | 已加核实说明 |
| `topic_matrix.md` | 主题树,可喂给 mindmap-render | — |
| `experiment_plan.md` | 实验方案:假设、网格、埋点、判据、时间线 | 已完成 |
| `idea_task_vector_rescaling.md` | 任务向量重标定:零成本恢复的假设、E1/E2/E3、判据 | 已完成 |
| `HANDOFF.md` | 给执行实验的模型/人的操作手册 | 已完成 |
| `QUICKSTART.md` | 从零到 Step 2 的精确命令与验收数字 | 已完成 |
| `DECISIONS.md` | 已锁定与 TBD@run 的选择清单 | 已完成 |
| `configs/models.yaml` | 模型选型(Qwen3 0.6B/1.7B/8B)与理由 | 已完成 |
| `configs/tasks.yaml` | 16 个 Reasoning Gym 任务的配置 | 已写,注册键待核对 |
| `configs/grid.yaml` | K 网格、几何因子、预算协议 | 已写 |
| `scoring/teacher_scorer.py` | 教师打分接口 + 全词表 KL 的纯 Python 参考实现 | 自测通过 |
| `scripts/eval.py` | 评测与指标计算骨架 | 自测通过 |
| `paper_skeleton.md` | 论文骨架:intro + 方法 + claim→experiment 映射 | 已完成 |

## 三份代码/配置怎么配合

```
tasks.yaml ──► 16 个任务,分 S/M/L/X 四层
                │
grid.yaml ──────┼──► K 扫描(1/2/4/8/16)
                │    ├─ 预算协议 P1/P2/P3
                │    └─ 几何因子 compat_8 / conflict_8 / ramp
                │
teacher_scorer.py ──► 给定学生 rollout,算每个 token 的教师 KL
                │      ├─ topk_kl_intersection(便宜,跑网格)
                │      └─ full_vocab_kl_from_hidden(精确,复核主结论)
                │
eval.py ────────► 读 results.jsonl,算 τ_d / macro / worst / seesaw + bootstrap CI
```

### 关键接口

`teacher_scorer.py` 里两个函数:

- `topk_kl_intersection(logp_s_topk, idx_s, logp_t_topk, idx_t)`
  → `(kl, student_mass, teacher_mass)`。这是估计量,必须报告交集外丢失的质量。

- `full_vocab_kl_from_hidden(logp_s, h_t, W, b, chunk)`
  → 精确 KL,不需要materialize教师 logits。

第二个的关键恒等式写在文件头:

```
KL(p_s‖p_t) = Σ p_s log p_s − (p_sᵀW)·h_t + logZ_t
```

中间项只需要 `d` 维向量与隐状态做内积。显存 O(d + chunk),计算 O(|V|·d)。

生产版把 list 换成张量即可,签名不变。

## 脚本骨架

| 脚本 | 作用 | 状态 |
|---|---|---|
| `scripts/build_tasks.py` | Step 0:核对 RG 注册表、生成数据 | 已实现(v0.1.19 API) |
| `scripts/measure_norm.py` | 从 fp32 master 测 ‖τ‖、分组、head 占比、bf16 敏感性 | 已实现 |
| `scripts/rescale.py` | `θ' = θ0 + α(θd − θ0)`,并验证 bf16 元素变化 | 已实现 |
| `scripts/train_specialist.py` | GRPO 专才训练 | 配置已定;verl 调用待接 |
| `scripts/distill.py` | MOPD 主循环 + P1/P2/P3 分配 | 分配逻辑已实现并测试;verl 调用待接 |
| `scripts/w0.py` | 预算分数 × α 网格 | 网格与 CSV schema 已定;逐行循环待接 |
| `scripts/eval.py` | τ_d / macro / worst / seesaw + bootstrap | 已实现并自测 |

所有脚本 `--help` 可运行;`distill.py`、`w0.py`、`train_specialist.py` 支持 `--dry-run`。

## 怎么跑

```bash
# 1. 接口自测(无需 numpy/torch)
python3 scoring/teacher_scorer.py
python3 scripts/eval.py --self-test

# 2. 有结果之后
python3 scripts/eval.py \
  --results results.jsonl \
  --baseline baseline.json \
  --teachers teachers.json \
  --out out/
```

`results.jsonl` 每行:

```json
{"model":"qwen3-1.7b","seed":42,"k":8,"condition":"P1",
 "taskset":"k8_a","task":"knights","qid":"knights-0001","correct":1}
```

## 已核实 vs 待核对

**已核实(arXiv 全文或 API)**

- MOPD 论文 §4.4.2:同源教师是稳定训练的前提;异源大教师导致 top-k 在第 18 步崩溃。
- Open-MOPD:28.05 vs 31.55;瓶颈是 token 预算错配,不是梯度冲突;8×A100 可复现。
- DN-MOPD:K=3 时 MOPD 打不过最佳单专才。
- Rethinking Self-Distillation:四种方法精度几乎相同,MOPD 贵 14.8–23.1×。
- Branch and Consolidate:97.0% / 79.8% / 42.3%。
- From Gradients:原始梯度近正交,Adam 后教师间余弦 0.83;top-64 梯度接近全词表。
- 28 篇的标题、作者、日期(arXiv API)。

**待核对(第一周必须做)**

- [ ] Reasoning Gym 的注册键格式与 16 个任务的 Config 字段
- [ ] 每个任务的难度设置能否让初始学生低于 40%
- [ ] Open-MOPD 的代码是否可获取,复现路径
- [ ] verl / slime 的四项验收(多教师前向、top-k logprob、权重换载、colocate)
- [ ] 单次蒸馏的真实 GPU 小时(先导后更新 `grid.yaml` 的 estimate)
- [ ] 评测噪声实测值(更新所有阈值)

## 下一步

0. **W0 模长前置实验**(约 10 GPU 小时):3 个任务 × 1000 步,每 50 步存 checkpoint,测准确率、‖τ‖、head 占比、梯度范数。判据见 `experiment_plan.md` §11.4。
1. 第一周:复现 Open-MOPD + 跑通 16 个任务 + 框架四项验收。
2. 第二周:训 16 个专才,过 expertise gate。
3. 第三周:先导 K=1/4/16,**执行止损判定**。
4. 通过后进入全量网格。

如果先导阶段信号太弱,转向几何轴(同一篇论文),或退到候选 2(坏教师病理传播)。
