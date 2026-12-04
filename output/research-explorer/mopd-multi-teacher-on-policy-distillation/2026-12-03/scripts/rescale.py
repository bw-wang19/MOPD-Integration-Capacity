#!/usr/bin/env python3
"""Rescale a specialist's task vector: theta' = theta_0 + alpha * (theta_d - theta_0).

This is the zero-training-cost intervention from idea_task_vector_rescaling.md.
It must be done on fp32 master weights: round-to-nearest bf16 export discards
most per-step updates (arXiv 2610.41073), so a small alpha may vanish silently.

Usage:
  python scripts/rescale.py --base <dir> --specialist <dir> --alpha 2.0 \
      --out checkpoints/.../rescaled --scope blocks
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


def load_state(path: str) -> dict:
    import torch
    p = Path(path)
    if p.is_file():
        if p.suffix == ".safetensors":
            from safetensors.torch import load_file
            return load_file(str(p))
        return torch.load(str(p), map_location="cpu")
    shards = sorted(p.glob("*.safetensors"))
    if shards:
        from safetensors.torch import load_file
        out = {}
        for f in shards:
            out.update(load_file(str(f)))
        return out
    shards = sorted(p.glob("*.bin"))
    if shards:
        out = {}
        for f in shards:
            out.update(torch.load(str(f), map_location="cpu"))
        return out
    raise FileNotFoundError(f"no weights under {path}")


def in_scope(name: str, scope: str) -> bool:
    n = name.lower()
    is_embed = ("embed" in n) or ("wte" in n)
    is_head = ("lm_head" in n) or n.endswith("output.weight")
    is_norm = "norm" in n
    if scope == "all":
        return True
    if scope == "blocks":
        return not (is_embed or is_head or is_norm)
    if scope == "head":
        return is_head
    raise ValueError(scope)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--specialist", required=True)
    ap.add_argument("--alpha", required=True, type=float)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scope", choices=["all", "blocks", "head"], default="all")
    ap.add_argument("--verify-bf16", action="store_true",
                    help="report the fraction of bf16 elements that changed vs the base")
    args = ap.parse_args()

    try:
        import torch
        from safetensors.torch import save_file
    except ImportError:
        print("torch and safetensors are required; run this in the GPU environment", file=sys.stderr)
        return 2

    base = load_state(args.base)
    spec = load_state(args.specialist)
    out = {}
    changed = 0
    numel = 0

    for k, v0 in base.items():
        if k not in spec:
            out[k] = v0
            continue
        v0f = v0.float()
        vdf = spec[k].float()
        if in_scope(k, args.scope):
            vn = v0f + args.alpha * (vdf - v0f)
        else:
            vn = vdf
        # keep the base dtype for storage
        out[k] = vn.to(v0.dtype)
        if args.verify_bf16:
            b0 = v0f.to(torch.bfloat16)
            bn = out[k].float().to(torch.bfloat16)
            changed += int((b0 != bn).sum().item())
            numel += v0f.numel()

    dest = Path(args.out)
    dest.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in out.items()}, str(dest / "model.safetensors"))

    # copy config / tokenizer files from the base directory
    bp = Path(args.base)
    if bp.is_dir():
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json",
                     "special_tokens_map.json", "generation_config.json"):
            src = bp / name
            if src.exists():
                shutil.copy2(src, dest / name)

    report = {"alpha": args.alpha, "scope": args.scope, "out": str(dest)}
    if args.verify_bf16 and numel:
        frac = changed / numel
        report["bf16_changed_fraction"] = frac
        report["warning"] = None if frac >= 0.01 else "less than 1% of bf16 elements changed; alpha may be lost in export"
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
