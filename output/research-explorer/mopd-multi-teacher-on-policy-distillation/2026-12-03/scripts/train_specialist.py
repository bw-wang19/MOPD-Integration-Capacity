#!/usr/bin/env python3
"""Train one domain specialist with GRPO from the student's SFT checkpoint.

The skeleton builds the config and checks the same-origin constraint. The
actual verl launch is a TODO: verl's config schema changes between versions,
so pin a commit (DECISIONS.md D1/T1) and fill `launch_verl()` for that commit.

Usage:
  python scripts/train_specialist.py \
      --student-sft checkpoints/qwen3-1.7b/sft \
      --task simple_eq --steps 1000 \
      --out checkpoints/qwen3-1.7b/specialists/simple_eq --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def build_verl_config(args) -> dict:
    """Placeholder mapping to verl's PPO/GRPO config.

    TODO: replace the keys with the ones your pinned verl commit expects.
    Keep the values here as the single source of truth so that every specialist
    uses identical settings (HANDOFF control #3).
    """
    return {
        "algorithm": "grpo",
        "data": {
            "train_files": f"artifacts/train_sets/{args.task}.jsonl",
            "prompt_key": "question",
            "max_prompt_length": 1024,
            "max_response_length": args.max_len,
        },
        "actor_rollout_ref": {
            "model": {"path": args.student_sft},
            "rollout": {"n": args.rollouts, "temperature": 1.0, "dtype": "bfloat16"},
            "actor": {"lr": args.lr, "ppo_mini_batch_size": args.batch},
        },
        "trainer": {"total_epochs": 1, "total_steps": args.steps},
        "reward": {"type": "reasoning_gym_verifier", "task": args.task},
        # precision: keep fp32 master; export with stochastic rounding
        "precision": {"master": "fp32", "export_rounding": "stochastic"},
    }


def launch_verl(cfg: dict, out: str) -> None:
    """TODO: call the verl entry point for your pinned commit."""
    raise NotImplementedError(
        "wire this to verl's trainer for your pinned commit; "
        "the config dict above is the contract"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student-sft", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--rollouts", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not Path(args.student_sft).exists() and not args.dry_run:
        print(f"student SFT checkpoint not found: {args.student_sft}", file=sys.stderr)
        return 2

    cfg = build_verl_config(args)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with open(Path(args.out) / "train_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    print(json.dumps({"task": args.task, "out": args.out, "same_origin": args.student_sft}, indent=2))
    if args.dry_run:
        return 0
    launch_verl(cfg, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
