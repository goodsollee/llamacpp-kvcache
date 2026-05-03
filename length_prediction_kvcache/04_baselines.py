#!/usr/bin/env python3
"""Numeric baselines for length prediction on SPRV.

Reads: labeled_{model}.jsonl (training distribution), decode_token_counts_{model}.json (GT)
Writes: results/baselines_{model}.json

Baselines:
  - mean / median of training distribution (per task + overall)
  - log-linear regression: decode ~ a + b*log(context_tokens) per task
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    MODEL_MAP, RESULTS, MANIFEST,
    compute_metrics, labeled_path, sprv_gt_path,
)


def load_sprv_eval(gt_file):
    with open(MANIFEST) as f:
        manifest = json.load(f)
    with open(gt_file) as f:
        gt = json.load(f)
    out = []
    for ctx_id, info in sorted(manifest.items()):
        task = "qa" if info["dataset"] == "qa_short" else "summ"
        out.append({
            "ctx_id": ctx_id, "task": task,
            "context_tokens": gt[ctx_id]["context_tokens"],
            "decode_tokens": gt[ctx_id]["decode_tokens"],
        })
    return out


def fit_linreg(labeled):
    """Per-task OLS: log(ctx) → decode_tokens. Returns {'qa': (a,b,n), 'summ': (a,b,n)}."""
    fits = {}
    for task in ["qa", "summ"]:
        xs, ys = [], []
        for e in labeled:
            if e["task"] != task: continue
            ct = e.get("context_tokens_actual") or e.get("context_tokens", 1)
            xs.append(math.log(max(ct, 1)))
            ys.append(e["decode_tokens"])
        if not xs: continue
        mx, my = sum(xs)/len(xs), sum(ys)/len(ys)
        num = sum((x-mx)*(y-my) for x,y in zip(xs,ys))
        den = sum((x-mx)**2 for x in xs)
        b = num/den if den else 0
        a = my - b*mx
        fits[task] = {"a": a, "b": b, "n": len(xs)}
    return fits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5-3b", choices=list(MODEL_MAP))
    args = parser.parse_args()

    lp = labeled_path(args.model)
    gt_file = sprv_gt_path(args.model)
    print(f"Labels: {lp}\nGT: {gt_file}")

    labeled = [json.loads(line) for line in open(lp)]
    eval_set = load_sprv_eval(gt_file)

    # Train stats per task
    stats = {}
    for task in ["qa", "summ"]:
        vals = sorted(e["decode_tokens"] for e in labeled if e["task"] == task)
        if not vals: continue
        stats[task] = {"mean": sum(vals)/len(vals),
                       "median": vals[len(vals)//2]}
    print(f"Train stats: {stats}")

    def pred_mean(task): return round(stats[task]["mean"]) if task in stats else 0
    def pred_median(task): return round(stats[task]["median"]) if task in stats else 0

    # Mean / Median predictions
    mean_all = [(pred_mean(e["task"]), e["decode_tokens"]) for e in eval_set]
    med_all = [(pred_median(e["task"]), e["decode_tokens"]) for e in eval_set]

    # Linreg predictions
    fits = fit_linreg(labeled)
    print(f"Linreg fits: {fits}")
    def pred_lr(task, ctx_tokens):
        if task not in fits: return 0
        return max(1, round(fits[task]["a"] + fits[task]["b"] * math.log(max(ctx_tokens, 1))))
    lr_all = [(pred_lr(e["task"], e["context_tokens"]), e["decode_tokens"]) for e in eval_set]

    def split(pairs, task):
        if task == "all": return pairs
        return [p for p, e in zip(pairs, eval_set) if e["task"] == task]

    out = {"train_stats": stats, "linreg_fits": fits, "metrics": {}}
    for method, pairs in [("mean", mean_all), ("median", med_all), ("log_linreg", lr_all)]:
        out["metrics"][method] = {
            "overall": compute_metrics(split(pairs, "all")),
            "qa": compute_metrics(split(pairs, "qa")),
            "summ": compute_metrics(split(pairs, "summ")),
        }

    RESULTS.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS / f"baselines_{args.model}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    # Print table
    print(f"\n{'Method':<14s} {'split':<8s} {'MAE':>7s} {'MAPE%':>7s} {'R²':>7s} {'w20%':>7s}")
    print("-" * 55)
    for method in ["mean", "median", "log_linreg"]:
        for split_name in ["overall", "qa", "summ"]:
            m = out["metrics"][method][split_name]
            if "MAE" in m:
                print(f"{method:<14s} {split_name:<8s} {m['MAE']:>7.1f} {m['MAPE_pct']:>7.1f} {m['R2']:>7.3f} {m['within_20pct']:>7.1f}")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
