# QUICKSTART

- 日期:2026-12-04
- 目标:让另一个执行者从零把实验跑到 Step 2,不产生不可比的结果
- 详细判据见 `experiment_plan.md`;控制项见 `HANDOFF.md`

---

## 0. 你需要什么

| 项 | 要求 |
|---|---|
| GPU | 8×H100 80GB(主实验);4×8 集群用于多种子并行 |
| 磁盘 | ≥2 TB(`/workspace`) |
| Python | 3.11 |
| CUDA | 与 verl / vLLM 版本匹配(开跑时锁定) |
| 框架 | **verl**(见 `DECISIONS.md`) |
| 数据 | `reasoning-gym`(Apache-2.0) |

---

## 1. 拉仓库、建环境

```bash
git clone https://github.com/bw-wang19/MOPD-Integration-Capacity.git
cd MOPD-Integration-Capacity
uv venv .venv && source .venv/bin/activate

# 数据生成只需要 reasoning-gym
uv pip install reasoning-gym

# verl 按 DECISIONS.md 里锁定的 commit 安装
git clone https://github.com/volcengine/verl.git third_party/verl
cd third_party/verl && git checkout <PINNED_COMMIT> && uv pip install -e . && cd ../..
```

> `PINNED_COMMIT` 在开跑时写入 `DECISIONS.md`。不要用 `main`,否则不同人装到不同版本。

---

## 2. 目录布局

```
MOPD-Integration-Capacity/
  output/research-explorer/.../2026-12-03/   # 计划与代码(当前目录)
  checkpoints/<student>/sft/                 # 学生初始化
  checkpoints/<student>/specialists/<task>/  # 16 个专才
  artifacts/
    tasks_registry.json
    eval_sets/<task>.jsonl
    w0/
    open_mopd_repro/
  runs/<run_id>/                             # 每次蒸馏
```

`run_id` 规则:`<student>_K<K>_<protocol>_<seed>`,例如 `qwen3-1.7b_K8_P1_s42`。

---

## 3. Step 0:任务注册表(CPU,约 1 天)

```bash
python scripts/build_tasks.py \
  --tasks configs/tasks.yaml \
  --out artifacts/ \
  --seed-train 1000 \
  --seed-eval 2000 \
  --n-eval 500
```

它做四件事:

1. 把 `rg_task` 映射到实际注册键;
2. 逐个打印 Config 字段(需要人工确认);
3. 生成训练/评测集并去重;
4. 写 `artifacts/tasks_registry.json`。

**验收**:16 个任务全部映射成功;每个任务的初始学生准确率在 10–40%。不满足就调难度或剔除,并在 `artifacts/tasks_registry.json` 里记录原因。

---

## 4. Step 1:复现 Open-MOPD(GPU,约 1 周)

```bash
# 按 Open-MOPD 的配置训练三个专才,然后跑 M-OPD 与 per-domain OPD
python scripts/train_specialist.py --config configs/repro_open_mopd.yaml
python scripts/distill.py --config configs/repro_open_mopd.yaml --protocol P1
```

**验收**:M-OPD 平均 28.05,per-domain OPD 31.55,偏差 ≤1 分。对不上就停,先修流水线。

---

## 5. Step 2:W0 / E1(约 5 GPU 小时)

```bash
python scripts/w0.py \
  --student Qwen/Qwen3-1.7B-Base \
  --tasks simple_eq,knights,arith_basic \
  --fractions 0.25,0.5,1.0 \
  --alphas 0.5,0.75,1.0,1.25,1.5,2.0,2.5 \
  --out artifacts/w0/
```

**验收**:

- 每个 (f, α) 都有准确率、熵、漂移、`cos(τ_f, τ_1)`;
- 重标定后 bf16 元素变化比例 >1%(否则 α 没生效);
- `verdict.md` 明确写出窗口是否存在。

**这是第一个 go/no-go。** 窗口不存在就停,不要进 K 扫描。

---

## 6. Step 3:K 扫描

```bash
# 先训 16 个专才(每个学生规模一次)
python scripts/train_specialist.py --config configs/specialists_qwen3_1.7b.yaml

# 再按网格跑蒸馏
python scripts/distill.py --grid configs/grid.yaml --student qwen3-1.7b
```

**验收**:13 个子集 × 3 seed;每个 run 产出 `runs/<run_id>/` 下的五个文件(见 HANDOFF §8)。

---

## 7. Step 4:E2 / E3

```bash
python scripts/distill.py --config configs/e2_rescale.yaml
python scripts/distill.py --config configs/e3_rescale_vs_weight.yaml
```

判据见 `experiment_plan.md` §12.5。

---

## 8. 每一步都要检查的三件事

1. **同源**:所有专才的 init 都是 `checkpoints/<student>/sft`,不是 base,也不是别的 checkpoint。
2. **精度**:norm 从 fp32 master 测;导出用 stochastic rounding;α 改变后验证 bf16 元素变化。
3. **产物**:`config.yaml`、`git_commit.txt`、`metrics.json`、`per_domain.csv`、`notes.md` 五个文件齐全。

---

## 9. 卡住时先看哪里

| 症状 | 先查 |
|---|---|
| 任务映射失败 | `artifacts/tasks_registry.json` 的 `unmatched` 字段 |
| 专才过不了门槛 | 难度参数;不要加预算 |
| 复现数字对不上 | 评测解析器、decoding、数据 split |
| norm 几乎为 0 | 是不是用了 bf16 checkpoint |
| α 没效果 | bf16 元素变化比例 |
| 训练不稳 | LR、clip、lag(bf16 导出) |
