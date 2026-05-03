#!/usr/bin/env python3
"""
Step 0: Measure Head Union Effective Ratio from KVZip masks.

Measures how much per-head union inflates the keep ratio compared to raw target ratio.
This determines feasibility of per-layer head-union approach vs per-KV-head masking.

Usage:
    python3 measure_head_union.py --mask-dir /path/to/kvzip/masks/
    python3 measure_head_union.py --mask-file /path/to/mask.pt

Expected mask shape: (n_layers, n_heads_kv, ctx_len) boolean tensor
"""

import argparse
import json
import os
import sys

try:
    import torch
except ImportError:
    print("ERROR: torch required. Install with: pip install torch", file=sys.stderr)
    sys.exit(1)


def analyze_mask(valid: torch.Tensor, label: str = ""):
    """Analyze a KVZip validity mask tensor.

    Args:
        valid: boolean tensor of shape (n_layers, n_heads_kv, ctx_len)
        label: descriptive label for output
    """
    assert valid.dim() == 3, f"Expected 3D tensor, got {valid.dim()}D"
    n_layers, n_heads_kv, ctx_len = valid.shape

    print(f"\n{'='*60}")
    if label:
        print(f"  {label}")
    print(f"  Shape: ({n_layers} layers, {n_heads_kv} KV heads, {ctx_len} ctx)")
    print(f"{'='*60}")

    # Raw per-head keep ratio
    raw_ratio = valid.float().mean().item()
    print(f"\n  Raw keep ratio (target): {raw_ratio:.4f}")

    # Per-layer head union: position kept if ANY head keeps it
    layer_union = valid.any(dim=1)  # (n_layers, ctx_len)
    effective_ratio_per_layer = layer_union.float().mean(dim=1)  # (n_layers,)

    print(f"\n  Per-layer effective ratio (head union):")
    print(f"    Mean:  {effective_ratio_per_layer.mean().item():.4f}")
    print(f"    Min:   {effective_ratio_per_layer.min().item():.4f} (layer {effective_ratio_per_layer.argmin().item()})")
    print(f"    Max:   {effective_ratio_per_layer.max().item():.4f} (layer {effective_ratio_per_layer.argmax().item()})")
    print(f"    Std:   {effective_ratio_per_layer.std().item():.4f}")

    # Cross-layer union: position kept if ANY layer keeps it
    cross_layer_union = layer_union.any(dim=0)  # (ctx_len,)
    memory_ratio = cross_layer_union.float().mean().item()
    print(f"\n  Cross-layer union (memory allocation ratio): {memory_ratio:.4f}")

    # Inflation factor
    inflation = effective_ratio_per_layer.mean().item() / max(raw_ratio, 1e-8)
    print(f"  Inflation factor (effective/raw): {inflation:.2f}x")

    # Per-layer detail
    print(f"\n  Per-layer breakdown:")
    for il in range(n_layers):
        per_head_ratios = valid[il].float().mean(dim=1)  # (n_heads_kv,)
        head_str = ", ".join(f"{r:.3f}" for r in per_head_ratios.tolist())
        print(f"    Layer {il:2d}: union={effective_ratio_per_layer[il]:.4f}  heads=[{head_str}]")

    # Feasibility verdict
    eff = effective_ratio_per_layer.mean().item()
    print(f"\n  VERDICT:", end=" ")
    if eff < 0.5:
        print(f"EXCELLENT - per-layer union feasible (eff={eff:.3f} < 0.5)")
    elif eff < 0.7:
        print(f"ACCEPTABLE - per-layer union OK, monitor accuracy (eff={eff:.3f})")
    else:
        print(f"WARNING - consider per-KV-head masking (eff={eff:.3f} > 0.7)")

    # Return summary dict
    return {
        "n_layers": n_layers,
        "n_heads_kv": n_heads_kv,
        "ctx_len": ctx_len,
        "raw_ratio": raw_ratio,
        "effective_ratio_mean": eff,
        "effective_ratio_min": effective_ratio_per_layer.min().item(),
        "effective_ratio_max": effective_ratio_per_layer.max().item(),
        "memory_ratio": memory_ratio,
        "inflation": inflation,
    }


def main():
    parser = argparse.ArgumentParser(description="Measure KVZip head union effective ratio")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--mask-file", type=str, help="Path to mask .pt file")
    group.add_argument("--mask-dir", type=str, help="Directory containing mask .pt files")
    parser.add_argument("--output", type=str, help="Output JSON summary file")
    args = parser.parse_args()

    results = []

    if args.mask_file:
        mask_files = [args.mask_file]
    else:
        mask_files = sorted([
            os.path.join(args.mask_dir, f)
            for f in os.listdir(args.mask_dir)
            if f.endswith('.pt') or f.endswith('.pth')
        ])

    if not mask_files:
        print("ERROR: No mask files found", file=sys.stderr)
        sys.exit(1)

    for path in mask_files:
        print(f"\nLoading: {path}")
        data = torch.load(path, map_location="cpu", weights_only=True)

        # Handle different formats
        if isinstance(data, torch.Tensor):
            valid = data
        elif isinstance(data, dict):
            # Try common keys
            for key in ["valid", "mask", "kv_valid", "kv_mask"]:
                if key in data:
                    valid = data[key]
                    break
            else:
                print(f"  WARNING: Unknown dict keys: {list(data.keys())}, skipping")
                continue
        else:
            print(f"  WARNING: Unknown format {type(data)}, skipping")
            continue

        label = os.path.basename(path)
        result = analyze_mask(valid.bool(), label=label)
        result["file"] = path
        results.append(result)

    if args.output and results:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSummary written to: {args.output}")


if __name__ == "__main__":
    main()
