#!/usr/bin/env python3
"""Multi-teacher on-policy distillation loop (verl skeleton).

This file fixes the interfaces and the budget-allocation logic. The rollout,
teacher scoring and optimizer step are TODOs, because they depend on the pinned
verl commit and on the teacher-serving implementation.

Allocation protocols (see experiment_plan.md section 3.2):
  P1 fixed total      : batch split evenly across K
  P2 fixed per-domain : per_domain prompts per domain; total grows with K
  P3 token-balanced   : fixed total, allocation inversely proportional to the
                        measured supervised-token share, then clipped

Usage:
  python scripts/distill.py --student <dir> --teachers t1,t2,... --protocol P1 \
      --k 8 --steps 600 --estimator topk --out runs/<run_id> --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def largest_remainder(values: list[float], total: int) -> list[int]:
    """Integer allocation that sums to `total`, proportional to `values`."""
    s = sum(values)
    if s <= 0:
        raise ValueError("allocation weights must sum to a positive number")
    raw = [v / s * total for v in values]
    out = [int(x) for x in raw]
    rem = total - sum(out)
    order = sorted(range(len(raw)), key=lambda i: raw[i] - out[i], reverse=True)
    for i in order[:rem]:
        out[i] += 1
    return out


def allocate(protocol: str, k: int, budget: int,
             token_shares: list[float] | None = None,
             per_domain: int = 32,
             clip: tuple[float, float] = (0.2, 5.0)) -> list[int]:
    if protocol == "P1":
        return largest_remainder([1.0] * k, budget)
    if protocol == "P2":
        return [per_domain] * k
    if protocol == "P3":
        if not token_shares or len(token_shares) != k:
            raise ValueError("P3 needs one token share per domain")
        w = [1.0 / max(t, 1e-9) for t in token_shares]
        mean = sum(w) / len(w)
        w = [min(max(x / mean, clip[0]), clip[1]) for x in w]
        return largest_remainder(w, budget)
    raise ValueError(protocol)


def build_plan(protocol: str, teachers: list[str], budget: int,
               token_shares: list[float] | None = None) -> dict:
    counts = allocate(protocol, len(teachers), budget, token_shares)
    return {
        "protocol": protocol,
        "k": len(teachers),
        "per_domain_prompts": dict(zip(teachers, counts)),
        "total_prompts_per_step": sum(counts),
    }


def rollout_and_distill(plan: dict, student: str, estimator: str, steps: int, out: str) -> None:
    """TODO: wire to verl.

    Required pieces:
      1. sample prompts per domain according to plan["per_domain_prompts"];
      2. roll out with the student (vLLM);
      3. score each rollout with the routed teacher:
           - topk: top-64 intersection reverse KL (scorer.teacher_scorer)
           - full: full-vocabulary KL via hidden state + head
      4. step the optimizer; keep fp32 master weights;
      5. export with stochastic rounding (arXiv 2610.41073), not round-to-nearest.
    """
    raise NotImplementedError("wire this to verl for the pinned commit")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student", required=True)
    ap.add_argument("--teachers", required=True, help="comma-separated teacher ids or paths")
    ap.add_argument("--protocol", choices=["P1", "P2", "P3"], default="P1")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--budget", type=int, default=128, help="prompts per step (P1/P3)")
    ap.add_argument("--per-domain", type=int, default=32, help="prompts per domain (P2)")
    ap.add_argument("--token-shares", default=None, help="comma-separated, for P3")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--estimator", choices=["topk", "full"], default="topk")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    teachers = [t for t in args.teachers.split(",") if t]
    if args.k is not None and args.k != len(teachers):
        print(f"--k {args.k} != {len(teachers)} teachers", file=sys.stderr)
        return 2
    shares = [float(x) for x in args.token_shares.split(",")] if args.token_shares else None

    plan = build_plan(args.protocol, teachers, args.budget, shares)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with open(Path(args.out) / "plan.json", "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2, ensure_ascii=False)
    print(json.dumps(plan, indent=2, ensure_ascii=False))

    if args.dry_run:
        return 0
    rollout_and_distill(plan, args.student, args.estimator, args.steps, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
