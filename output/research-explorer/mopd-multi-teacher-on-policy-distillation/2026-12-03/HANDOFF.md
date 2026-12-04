# Handoff:如何运行这组实验

- 日期:2026-12-04
- 适用对象:接手执行实验的模型或工程师
- 仓库:https://github.com/bw-wang19/MOPD-Integration-Capacity

---

## 0. 这个仓库是什么

**规划、配置和骨架代码。尚未跑过任何 GPU 实验。** 仓库里没有任何实验结果,不要假设已有基线。

---

## 1. 先读什么

按顺序:

1. `README.md`(项目入口)
2. `experiment_plan.md` §11–12(模长、重标定)
3. `idea_task_vector_rescaling.md`(零成本重标定的完整假设)
4. `configs/tasks.yaml`、`configs/grid.yaml`
5. `paper_skeleton.md` §3、§4.1(claim → experiment 的映射)

---

## 2. 不可协商的控制

任何一条不满足,实验结论就不成立:

1. **同源**:所有专才从学生的同一个 SFT checkpoint 分叉。MOPD 论文 §4.4.2 已证明异源教师会训崩。
2. **专家门槛**:每个专才在自身任务上 ≥80%,比初始学生高 ≥40 分,在其他任务上漂移 ≤5 分。不过关就调难度或剔除,**不要延长训练**。
3. **配置对齐**:batch size、数据量、LR schedule 形状与峰值、优化器超参全部固定。
4. **全任务评测**:无论用哪 K 个领域训练,都在全部 16 个任务上评。
5. **几何划分先定**:compat / conflict 两个集合在看迁移结果之前固定,依据只有输出格式和任务定义。
6. **噪声**:同一 checkpoint 重复评测 3 次,得到 noise。
7. **阈值单位**:所有判据以 noise 为单位,不用绝对分数。
8. **精度**:训练与测量都用 fp32 master;导出用 stochastic rounding 或 error feedback,不要用 round-to-nearest。α 重标定后必须检查 bf16 元素变化比例。依据:arXiv 2610.41073 显示 round-to-nearest 导出会丢弃大部分单步更新(Qwen3-1.7B 每步仅 0.4–0.5% 服务权重变化,served policy 落后 50–150 步)。

---

## 3. Step 0:核对任务注册表(CPU,约 1 天)

```bash
uv venv .venv && source .venv/bin/activate
uv pip install reasoning-gym
python -c "import reasoning_gym; print(sorted(reasoning_gym.list_tasks()))"
```

任务:

- 把 `configs/tasks.yaml` 里的 16 个 `rg_task` 映射到实际注册键;
- 逐个打开 Config dataclass,记录字段名与默认值;
- 调难度,让初始学生在每个任务上低于 40%;
- 生成训练集(seed 1000)与评测集(seed 2000,每任务 500 题);
- 去重、去污染,保存题干哈希。

**产物**:`artifacts/tasks_registry.json`、`artifacts/eval_sets/*.jsonl`。

**这一步不做完,后面全是空转。**

---

## 4. Step 1:复现 Open-MOPD(8×A100,约 1 周)

- 学生 `SmolLM3-3B-Base`;三个专才 math / code / IF;oracle routing;
- 目标数字:**28.05(M-OPD)vs 31.55(单领域分别蒸馏)**;
- 偏差超过 1 分就停下来修流水线,不要继续。

**产物**:`artifacts/open_mopd_repro/`。

---

## 5. Step 2:W0 / E1(约 5 GPU 小时)

二维网格:

- 预算分数 f ∈ {0.25, 0.5, 1.0};
- α ∈ {0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5}。

每个 (f, α) 测:自身准确率、熵、其他任务漂移、困惑度、`cos(τ_f, τ_1)`。

**判据**:

- f=0.5、α≈2 恢复 f=1、α=1 的 ≥80%,且熵降 ≤20%、漂移 ≤5 → 窗口存在,继续 E2/E3;
- 否则 → 停止,写 `verdict.md`,只保留 Claim A。

**导出检查**:重标定后统计被改变的 bf16 元素比例。低于 1% 说明 α 没生效,先修导出规则(参考 Fair Cast:stochastic rounding / error feedback),不要继续跑。

**产物**:`artifacts/w0/`(CSV + 三条曲线 + `verdict.md`)。

---

## 6. Step 3:K 扫描

按 `configs/grid.yaml`:

- K ∈ {1, 2, 4, 8, 16};
- 13 个子集 × 3 个学生种子;
- 预算协议 P1(固定总量)、P2(固定每领域)、P3(token 份额拉平)在 K=8/16 上对比;
- 几何因子:compat_8 / conflict_8 / 冲突递增。

**判据**见 `experiment_plan.md` §5.2。

---

## 7. Step 4:E2 / E3

**E2**:固定专才总预算(S2),K ∈ {4,8,16},对比:

1. α=1;
2. α 匹配到 `Nη`,截断在 E1 的有效区间;
3. α 匹配到全训练模长;
4. 全预算池(上界);
5. DN-MOPD 对照。

**E3**:K=8,2×2 `{α=1, α=match} × {w=1, w∝1/‖τ_d‖}`。

---

## 8. 产物格式

每个 run 写一个目录:

```
runs/<run_id>/
  config.yaml        # 实际使用的完整配置
  git_commit.txt     # git rev-parse HEAD
  metrics.json       # 汇总指标
  per_domain.csv     # 逐任务:acc, tau, n, ci
  notes.md           # 预期 / 实际 / 异常
```

`notes.md` 必须写:跑之前预期什么、实际看到什么、有没有异常。**不要只贴数字。**

---

## 9. 停止条件

任一触发,停下来写 `verdict.md`,不要继续烧卡:

- 专家门槛失败率 >25%;
- Open-MOPD 复现偏差 >1 分;
- W0 找不到 α 窗口;
- K 扫描在噪声内平坦。

---

## 10. 不要做

- 不要中途更换损失估计器(top-k 与全词表混用);
- 不要按验证集早停专才;
- 不要为了过门槛给单个任务加训练预算;
- 不要只报宏平均,必须报 worst-domain 和逐任务;
- 不要在看结果之后修改几何划分或有效性门槛;
- 不要把 `raw/` 里的 arXiv HTML 当实验数据。

---

## 11. 回报格式

每完成一个 Step,回一份:

```markdown
## Step X 结果

- 配置:[链接到 config.yaml]
- 种子:
- 关键指标:
- 与判据的对比:通过 / 不通过
- 异常:
- 下一步建议:
```

不要贴大段日志,贴指标和判定。
