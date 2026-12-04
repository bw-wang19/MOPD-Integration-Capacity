#!/usr/bin/env python3
"""Measure task-vector norms from fp32 master weights.

tau_d = theta_d - theta_0

Reports:
  - full-parameter L2
  - transformer-block-only L2
  - per-group breakdown: embedding / attention / mlp / lm_head / norm / other
  - lm_head share of the total norm
  - bf16 quantization: fraction of elements that change when cast to bf16

Why fp32: round-to-nearest bf16 export discards most per-step updates
(arXiv 2610.41073). Measuring from a bf16 checkpoint underestimates the norm.

Usage:
  python scripts/measure_norm.py --base <dir> --specialist <dir> --out norm.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def classify(name: str) -> str:
    n = name.lower()
    if "embed" in n or "wte" in n or "word_emb" in n:
        return "embedding"
    if "lm_head" in n or n.endswith("output.weight"):
        return "lm_head"
    if "norm" in n:
        return "norm"
    if "mlp" in n or "ffn" in n or "feed_forward" in n:
        return "mlp"
    if "attn" in n or "attention" in n:
        return "attention"
    return "other"


def load_state(path: str) -> dict:
    """Load a state dict from a file or a model directory."""
    import torch

    p = Path(path)
    if p.is_file():
        if p.suffix == ".safetensors":
            from safetensors.torch import load_file
            return load_file(str(p))
        return torch.load(str(p), map_location="cpu")

    if not p.is_dir():
        raise FileNotFoundError(path)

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

    raise FileNotFoundError(f"no *.safetensors or *.bin under {path}")


def dedup_tied(sd: dict) -> dict:
    """Drop duplicate tensors that share storage (tied embeddings)."""
    seen = set()
    out = {}
    for k, v in sd.items():
        ptr = v.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        out[k] = v
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="theta_0 (fp32 master or model dir)")
    ap.add_argument("--specialist", required=True, help="theta_d (fp32 master or model dir)")
    ap.add_argument("--out", required=True, help="output JSON path")
    args = ap.parse_args()

    try:
        import torch
    except ImportError:
        print("torch is required; run this in the GPU environment", file=sys.stderr)
        return 2

    base = dedup_tied(load_state(args.base))
    spec = dedup_tied(load_state(args.specialist))

    shared = sorted(set(base) & set(spec))
    missing = sorted(set(base) ^ set(spec))

    groups = {"embedding": 0.0, "attention": 0.0, "mlp": 0.0,
              "lm_head": 0.0, "norm": 0.0, "other": 0.0}
    blocks = 0.0
    total = 0.0
    changed = 0
    numel = 0

    for k in shared:
        tau = (spec[k].float() - base[k].float())
        sq = float((tau * tau).sum().item())
        n = tau.numel()
        total += sq
        g = classify(k)
        groups[g] += sq
        if g in ("attention", "mlp"):
            blocks += sq
        # bf16 sensitivity of the target: how much of theta_d survives bf16
        vf = spec[k].float()
        changed += int((vf.to(torch.bfloat16).float() != vf).sum().item())
        numel += n

    total_l2 = total ** 0.5
    out = {
        "base": args.base,
        "specialist": args.specialist,
        "n_tensors": len(shared),
        "missing_keys": missing[:20],
        "full_l2": total_l2,
        "blocks_l2": blocks ** 0.5,
        "groups_l2": {g: v ** 0.5 for g, v in groups.items()},
        "head_share": (groups["lm_head"] ** 0.5 / total_l2) if total_l2 > 0 else None,
        "bf16_changed_fraction_of_specialist": changed / numel if numel else None,
        "numel": numel,
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
