#!/usr/bin/env python3
"""
评测与指标计算骨架(纯标准库,可直接运行自测)。

输入
----
results.jsonl,每行一道题的判定结果:

    {"model":"qwen3-1.7b","seed":42,"k":8,"condition":"P1",
     "taskset":"k8_a","task":"knights","qid":"knights-0001","correct":1}

baseline.json:初始学生在每个任务上的准确率
    {"knights": 0.12, ...}

teachers.json:每个任务对应专才的准确率(可达提升的分母)
    {"knights": 0.86, ...}

输出
----
metrics.csv        每个 (model, seed, k, condition, taskset, task) 的准确率与 CI
summary.json       macro / worst / seesaw 的 τ 及其 CI
transfer.csv       逐任务的 τ

用法
----
    python3 eval.py --self-test
    python3 eval.py --results r.jsonl --baseline b.json --teachers t.json --out out/
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

Row = Dict[str, object]


# ---------------------------------------------------------------------------
# 读取与分组
# ---------------------------------------------------------------------------

def load_jsonl(path: str) -> List[Row]:
    rows: List[Row] = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: bad JSON: {e}") from e
    return rows


def group_rows(rows: Iterable[Row]) -> Dict[Tuple, Dict[str, int]]:
    """按 (model, seed, k, condition, taskset, task) 分组,组内 qid -> correctness。"""
    out: Dict[Tuple, Dict[str, int]] = defaultdict(dict)
    for r in rows:
        key = (
            str(r["model"]),
            int(r["seed"]),
            int(r["k"]),
            str(r["condition"]),
            str(r.get("taskset", "default")),
            str(r["task"]),
        )
        qid = str(r["qid"])
        if qid in out[key]:
            raise ValueError(f"duplicate qid {qid} for key {key}")
        out[key][qid] = int(r["correct"])
    return dict(out)


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------

def accuracy(d: Dict[str, int]) -> float:
    if not d:
        return float("nan")
    return sum(d.values()) / len(d)


def bootstrap_ci(
    d: Dict[str, int], n_boot: int = 1000, seed: int = 0, alpha: float = 0.05
) -> Tuple[float, float]:
    """对题目做有放回重采样,返回均值的百分位区间。"""
    if not d:
        return float("nan"), float("nan")
    vals = list(d.values())
    n = len(vals)
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            s += vals[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return lo, hi


def transfer_rate(acc_k: float, acc_0: float, acc_t: float, eps: float = 1e-6) -> float:
    """τ = (S_K − S_0) / (T − S_0)。

    分母是"可达提升"。若专才相对初始学生没有提升,返回 nan 而不是除零。
    """
    denom = acc_t - acc_0
    if denom <= eps:
        return float("nan")
    return (acc_k - acc_0) / denom


def aggregate(taus: Dict[str, float]) -> Dict[str, float]:
    """对逐任务 τ 做聚合。nan 被跳过,但会单独报告缺失数。"""
    vals = [v for v in taus.values() if not math.isnan(v)]
    if not vals:
        return {"macro": float("nan"), "worst": float("nan"),
                "best": float("nan"), "seesaw": float("nan"), "n": 0}
    return {
        "macro": sum(vals) / len(vals),
        "worst": min(vals),
        "best": max(vals),
        "seesaw": max(vals) - min(vals),
        "n": len(vals),
    }


# ---------------------------------------------------------------------------
# 自测
# ---------------------------------------------------------------------------

def _self_test() -> None:
    # τ 的基本代数
    assert abs(transfer_rate(0.5, 0.1, 0.9) - 0.5) < 1e-12
    assert transfer_rate(0.2, 0.3, 0.8) < 0      # 低于初始学生
    assert math.isnan(transfer_rate(0.5, 0.5, 0.5))  # 分母为 0

    # 聚合
    agg = aggregate({"a": 0.2, "b": 0.8, "c": float("nan")})
    assert agg["n"] == 2
    assert abs(agg["macro"] - 0.5) < 1e-12
    assert abs(agg["worst"] - 0.2) < 1e-12
    assert abs(agg["seesaw"] - 0.6) < 1e-12

    # bootstrap:全 1 时区间应退化到 1
    lo, hi = bootstrap_ci({f"q{i}": 1 for i in range(100)}, n_boot=200, seed=1)
    assert lo == hi == 1.0, (lo, hi)

    # 分组
    rows = [
        {"model": "m", "seed": 1, "k": 4, "condition": "P1",
         "taskset": "s", "task": "t", "qid": "q1", "correct": 1},
        {"model": "m", "seed": 1, "k": 4, "condition": "P1",
         "taskset": "s", "task": "t", "qid": "q2", "correct": 0},
    ]
    g = group_rows(rows)
    assert len(g) == 1
    assert accuracy(next(iter(g.values()))) == 0.5

    print("self-test OK: transfer_rate / aggregate / bootstrap / grouping.")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", help="results.jsonl")
    ap.add_argument("--baseline", help="baseline.json (task -> accuracy)")
    ap.add_argument("--teachers", help="teachers.json (task -> accuracy)")
    ap.add_argument("--out", default="out")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    if not (args.results and args.baseline and args.teachers):
        ap.error("--results, --baseline and --teachers are required (or use --self-test)")

    rows = load_jsonl(args.results)
    groups = group_rows(rows)
    with open(args.baseline, encoding="utf-8") as f:
        base = {k: float(v) for k, v in json.load(f).items()}
    with open(args.teachers, encoding="utf-8") as f:
        teach = {k: float(v) for k, v in json.load(f).items()}

    os.makedirs(args.out, exist_ok=True)

    # 1) 逐组准确率
    metrics = []
    for key, d in sorted(groups.items()):
        model, seed, k, cond, taskset, task = key
        acc = accuracy(d)
        lo, hi = bootstrap_ci(d, n_boot=args.n_boot, seed=seed)
        metrics.append({
            "model": model, "seed": seed, "k": k, "condition": cond,
            "taskset": taskset, "task": task, "n": len(d),
            "acc": acc, "ci_lo": lo, "ci_hi": hi,
        })

    with open(os.path.join(args.out, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
        w.writeheader()
        w.writerows(metrics)

    # 2) 逐任务 τ 与聚合
    transfers = []
    summary = defaultdict(list)
    for m in metrics:
        task = m["task"]
        if task not in base or task not in teach:
            continue
        tau = transfer_rate(m["acc"], base[task], teach[task])
        transfers.append({
            "model": m["model"], "seed": m["seed"], "k": m["k"],
            "condition": m["condition"], "taskset": m["taskset"],
            "task": task, "tau": tau,
            "acc": m["acc"], "base": base[task], "teacher": teach[task],
        })
        if not math.isnan(tau):
            summary[(m["model"], m["seed"], m["k"], m["condition"], m["taskset"])].append(
                (task, tau)
            )

    with open(os.path.join(args.out, "transfer.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(transfers[0].keys()))
        w.writeheader()
        w.writerows(transfers)

    agg_out = {}
    for key, pairs in summary.items():
        agg = aggregate(dict(pairs))
        agg_out["|".join(map(str, key))] = agg

    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(agg_out, f, ensure_ascii=False, indent=2, sort_keys=True)

    print(f"wrote {len(metrics)} metric rows, {len(transfers)} transfer rows, "
          f"{len(agg_out)} summaries to {args.out}")


if __name__ == "__main__":
    main()
