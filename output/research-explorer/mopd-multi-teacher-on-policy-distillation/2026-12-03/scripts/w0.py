#!/usr/bin/env python3
"""W0 / E1: budget-fraction x alpha grid for the rescaling hypothesis.

For each (f, alpha):
  1. locate the specialist checkpoint at budget fraction f;
  2. rescale its task vector by alpha (fp32);
  3. measure norm, entropy, accuracy, drift, cos(tau_f, tau_1);
  4. verify that the bf16 export actually changed.

This script orchestrates; the heavy lifting is in measure_norm.py, rescale.py
and the evaluation harness. `--dry-run` prints the grid and the CSV schema.

Usage:
  python scripts/w0.py --student Qwen/Qwen3-1.7B-Base \
      --tasks simple_eq,knights,arith_basic \
      --fractions 0.25,0.5,1.0 --alphas 0.5,0.75,1.0,1.25,1.5,2.0,2.5 \
      --out artifacts/w0 --dry-run
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CSV_COLUMNS = [
    "task", "fraction", "alpha_scope", "alpha",
    "accuracy", "entropy", "drift", "ppl",
    "cos_tau_f_1", "norm_full", "norm_blocks", "head_share",
    "bf16_changed_fraction", "export_ok",
]


def build_grid(tasks: list[str], fractions: list[float], alphas: list[float]) -> list[dict]:
    rows = []
    for task in tasks:
        for f in fractions:
            for a in alphas:
                rows.append({"task": task, "fraction": f, "alpha": a})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student", required=True)
    ap.add_argument("--tasks", required=True, help="comma-separated task ids")
    ap.add_argument("--fractions", default="0.25,0.5,1.0")
    ap.add_argument("--alphas", default="0.5,0.75,1.0,1.25,1.5,2.0,2.5")
    ap.add_argument("--scope", choices=["all", "blocks", "head"], default="all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    tasks = [t for t in args.tasks.split(",") if t]
    fractions = [float(x) for x in args.fractions.split(",")]
    alphas = [float(x) for x in args.alphas.split(",")]

    grid = build_grid(tasks, fractions, alphas)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "grid.json", "w", encoding="utf-8") as f:
        json.dump({"student": args.student, "scope": args.scope, "rows": grid}, f, indent=2)

    print(f"student: {args.student}")
    print(f"tasks:   {len(tasks)}  fractions: {len(fractions)}  alphas: {len(alphas)}")
    print(f"rows:    {len(grid)}")
    print("csv:     " + ",".join(CSV_COLUMNS))

    if args.dry_run:
        print(f"dry run: wrote {out/'grid.json'}")
        return 0

    # TODO: for each row:
    #   ckpt = checkpoints/<student>/specialists/<task>/step_<int(f*steps)>
    #   subprocess: rescale.py --base <sft> --specialist <ckpt> --alpha <a> --verify-bf16
    #   subprocess: measure_norm.py --base <sft> --specialist <rescaled> --out ...
    #   evaluate accuracy / entropy / drift with the eval harness
    #   stop if bf16_changed_fraction < 0.01 (export_ok = False)
    # then write results.csv and verdict.md (window exists / not).
    raise NotImplementedError("wire the per-row loop; the grid and CSV schema are fixed above")


if __name__ == "__main__":
    raise SystemExit(main())
