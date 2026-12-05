#!/usr/bin/env python3
"""Step 0: verify the Reasoning Gym registry and build train/eval sets.

Reasoning Gym has no fixed training set: it is a generator. This script calls
`reasoning_gym.create_dataset(task, size=N, seed=S, **config)` for each task,
writes JSONL, deduplicates by normalized question, and checks that the train and
eval splits are disjoint.

API verified against reasoning_gym 0.1.19:
  - create_dataset(name, size=..., seed=..., **config_kwargs)
  - each item has "question", "answer", "metadata"
  - dataset.score_answer(answer=..., entry=...) -> float (0/1)
  - get_score_answer_fn(name) for scoring without the dataset object

Difficulty is controlled by the per-task `config` dict in tasks.yaml. The
`difficulty.config_hint` field is only a hint; the real field names must be
checked against the task's Config dataclass.

Usage:
  python scripts/build_tasks.py --tasks configs/tasks.yaml --out artifacts/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def resolve(name: str, registry: list[str]) -> list[str]:
    """Try common key formats for a task name."""
    leaf = name.split("/")[-1]
    candidates = [name, name.replace("/", "."), name.replace("/", "_"), leaf]
    hits = [c for c in candidates if c in registry]
    if hits:
        return hits[:1]
    return [r for r in registry if r.endswith(leaf) or leaf in r][:5]


def normalize_question(q: str) -> str:
    return " ".join(q.split()).strip().lower()


def qhash(q: str) -> str:
    return hashlib.sha1(normalize_question(q).encode("utf-8")).hexdigest()


def generate(task_key: str, config: dict, size: int, seed: int) -> list[dict]:
    """Generate `size` items. Verified against reasoning_gym 0.1.19."""
    import reasoning_gym

    ds = reasoning_gym.create_dataset(task_key, size=size, seed=seed, **config)
    rows = []
    for x in ds:
        rows.append({
            "question": x["question"],
            "answer": x["answer"],
            "metadata": x.get("metadata", {}),
        })
    return rows


def dedup(rows: list[dict]) -> tuple[list[dict], int]:
    seen = set()
    out = []
    for r in rows:
        h = qhash(r["question"])
        if h in seen:
            continue
        seen.add(h)
        out.append(r)
    return out, len(rows) - len(out)


def write_jsonl(path: Path, rows: list[dict], task_id: str, rg_task: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            rec = {"task": task_id, "rg_task": rg_task, "qid": f"{task_id}-{i:06d}", **r}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="configs/tasks.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-train", type=int, default=1000)
    ap.add_argument("--seed-eval", type=int, default=2000)
    ap.add_argument("--n-train", type=int, default=8192)
    ap.add_argument("--n-eval", type=int, default=500)
    ap.add_argument("--dry-run", action="store_true", help="resolve names only")
    args = ap.parse_args()

    try:
        import yaml
        import reasoning_gym
    except ImportError as e:
        print(f"missing dependency: {e}. Run: uv pip install reasoning-gym pyyaml", file=sys.stderr)
        return 2

    cfg = yaml.safe_load(open(args.tasks, encoding="utf-8"))
    registry = sorted(reasoning_gym.list_tasks())
    print(f"registry: {len(registry)} tasks")

    out = Path(args.out)
    (out / "train_sets").mkdir(parents=True, exist_ok=True)
    (out / "eval_sets").mkdir(parents=True, exist_ok=True)

    report = {"registry_size": len(registry), "tasks": [], "unmatched": []}
    for t in cfg["tasks"]:
        hits = resolve(t["rg_task"], registry)
        entry = {
            "id": t["id"],
            "rg_task": t["rg_task"],
            "stratum": t["stratum"],
            "resolved": hits[:1],
            "candidates": hits,
            "config": t.get("config", {}),
        }
        report["tasks"].append(entry)
        if not hits:
            report["unmatched"].append(t["rg_task"])
        print(f"{t['id']:18s} {t['rg_task']:38s} -> {hits[:1] or 'UNMATCHED'}")

    if args.dry_run:
        with open(out / "tasks_registry.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"dry run: wrote {out/'tasks_registry.json'}; {len(report['unmatched'])} unmatched")
        return 0

    if report["unmatched"]:
        print("resolve all task names before generating data", file=sys.stderr)
        return 1

    for entry in report["tasks"]:
        key = entry["resolved"][0]
        config = entry["config"] or {}
        train = generate(key, config, args.n_train, args.seed_train)
        evald = generate(key, config, args.n_eval, args.seed_eval)
        train, dup_train = dedup(train)
        evald, dup_eval = dedup(evald)
        overlap = set(qhash(r["question"]) for r in train) & set(qhash(r["question"]) for r in evald)

        write_jsonl(out / "train_sets" / f"{entry['id']}.jsonl", train, entry["id"], key)
        write_jsonl(out / "eval_sets" / f"{entry['id']}.jsonl", evald, entry["id"], key)
        entry.update({
            "train_n": len(train), "eval_n": len(evald),
            "train_duplicates_removed": dup_train,
            "eval_duplicates_removed": dup_eval,
            "train_eval_overlap": len(overlap),
        })
        print(f"{entry['id']:18s} train={len(train):5d} eval={len(evald):4d} "
              f"dup=({dup_train},{dup_eval}) overlap={len(overlap)}")

    with open(out / "tasks_registry.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"wrote {out/'tasks_registry.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
