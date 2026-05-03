#!/usr/bin/env python3
"""Comparison table across models / methods.

Reads: results/eval_{model}_{tag}.json, results/eval_{model}_baseline.json, results/baselines_{model}.json
Writes: results/comparison.md
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODEL_MAP, RESULTS, CKPT


def load_json(p):
    p = Path(p)
    return json.load(open(p)) if p.exists() else None


def fmt(m):
    if not m or m.get("parsed", 0) == 0:
        return f"{'—':>6s} {'—':>6s} {'—':>6s} {'—':>6s} {'—':>6s}"
    return f"{m['MAE']:>6.1f} {m['MAPE_pct']:>6.1f} {m['R2']:>6.3f} {m['within_20pct']:>6.1f} {m['parsed']:>6d}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODEL_MAP.keys()))
    args = parser.parse_args()

    lines = ["# Length Prediction Comparison\n"]
    header = (
        f"| Method | split | MAE | MAPE% | R² | w20% | parsed |\n"
        f"|---|---|---|---|---|---|---|"
    )

    for model in args.models:
        lines.append(f"\n## {model}\n")
        lines.append(header)

        # Find LoRA tag (pick first dir with adapter)
        tag = None
        model_ckpt = CKPT / model
        if model_ckpt.exists():
            for d in sorted(model_ckpt.iterdir()):
                if (d / "adapter").exists():
                    tag = d.name
                    break

        lora = load_json(RESULTS / f"eval_{model}_{tag}.json") if tag else None
        base = load_json(RESULTS / f"eval_{model}_baseline.json")
        bases = load_json(RESULTS / f"baselines_{model}.json")

        for split in ["overall", "qa", "summ"]:
            if lora:
                m = lora["metrics"].get(split, {})
                lines.append(f"| **LoRA ({tag})** | {split} | " + " | ".join(fmt(m).split()) + " |")
            if base:
                m = base["metrics"].get(split, {})
                lines.append(f"| Base (no-LoRA) | {split} | " + " | ".join(fmt(m).split()) + " |")
            if bases:
                for meth in ["mean", "median", "log_linreg"]:
                    m = bases["metrics"][meth].get(split, {})
                    lines.append(f"| {meth} (train) | {split} | " + " | ".join(fmt(m).split()) + " |")

    out_path = RESULTS / "comparison.md"
    out_path.write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
