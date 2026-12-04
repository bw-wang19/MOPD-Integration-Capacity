#!/usr/bin/env python3
"""Step 0: verify the Reasoning Gym registry and build train/eval sets.

What this does:
  1. loads configs/tasks.yaml;
  2. resolves each `rg_task` against reasoning_gym.list_tasks();
  3. prints unresolved names and the closest candidates;
  4. (TODO) generates train/eval sets with different seeds and deduplicates.

The exact reasoning_gym API differs between versions. The generation step below
deliberately raises with instructions instead of guessing, so that Step 0 cannot
silently produce the wrong data.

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
    # suffix / substring fallback
    return [r for r in registry if r.endswith(leaf) or leaf in r][:5]


def normalize_question(q: str) -> str:
    return " ".join(q.split()).strip().lower()


def qhash(q: str) -> str:
    return hashlib.sha1(normalize_question(q).encode("utf-8")).hexdigest()


def generate(task_key: str, config: dict, size: int, seed: int) -> list[dict]:
    """TODO: adapt to the installed reasoning_gym version.

    Expected contract: return a list of {"question": str, "answer": str, ...}.
    Common entry points are `reasoning_gym.create_dataset(...)` or
    `reasoning_gym.TASK_REGISTRY[task_key].create_dataset(...)`.
    """
    import reasoning_gym  # noqa: F401

    raise NotImplementedError(
        "Adapt generate() to the installed reasoning_gym version. "
        "Inspect `dir(reasoning_gym)` and the task's Config dataclass, then "
        "implement the three-line call. Do not skip this: Step 0 must produce "
        "reproducible JSONL files before any GPU work."
    )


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

    report = {"registry_size": len(registry), "tasks": [], "unmatched": []}
    for t in cfg["tasks"]:
        hits = resolve(t["rg_task"], registry)
        entry = {"id": t["id"], "rg_task": t["rg_task"], "stratum": t["stratum"], "resolved": hits[:1], "candidates": hits}
        report["tasks"].append(entry)
        if not hits:
            report["unmatched"].append(t["rg_task"])
        print(f"{t['id']:18s} {t['rg_task']:38s} -> {hits[:1] or 'UNMATCHED'}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "tasks_registry.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    if args.dry_run:
        print(f"dry run: wrote {out/'tasks_registry.json'}; {len(report['unmatched'])} unmatched")
        return 0

    if report["unmatched"]:
        print("resolve all task names before generating data", file=sys.stderr)
        return 1

    # TODO: for each task, generate train/eval with different seeds, dedup by qhash,
    # write artifacts/eval_sets/<id>.jsonl, and verify the two sets are disjoint.
    raise NotImplementedError("see generate(): adapt to the installed reasoning_gym API")


if __name__ == "__main__":
    raise SystemExit(main())
