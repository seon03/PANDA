#!/usr/bin/env python3
"""
eval_seed_variance.py
=====================
Rollout seed variance experiment.

1000개 instruction을 각각 여러 seed(환자 모집단)로 평가하여
reward function의 변별력과 안정성을 검증한다.

흐름:
  1. label pkl에서 n_sample개(기본 1000) 랜덤 샘플링
  2. 각 instruction을 seeds × n_rollouts로 평가  →  4000번 dialogue() 호출
  3. 결과 분석: top/bottom gap, cross-seed Spearman ρ

Usage:
  python eval_seed_variance.py \\
      --label_pkl results/instruction_initial_label.pkl \\
      --n_sample 1000 \\
      --seeds 3 7 42 123 \\
      --n_rollouts 20 \\
      --workers 8 \\
      --top_n 20 --bottom_n 20 \\
      --out results/rollout_seed_variance.json

Smoke test:
  python eval_seed_variance.py --n_sample 10 --seeds 3 7 --n_rollouts 5
"""

import argparse
import json
import os
import pickle
import random as _random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations

sys.path.insert(0, os.path.dirname(__file__))
from run_rollout_reward import dialogue


# ─── Data loading ─────────────────────────────────────────────────────────────

def load_samples(pkl_path: str, n_sample: int, sample_seed: int):
    """pkl에서 n_sample개 랜덤 샘플링하여 반환."""
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    instructions = data["instructions"]
    personas     = data["persona"]
    accuracies   = data["accuracy"]

    indices = list(range(len(instructions)))
    if n_sample < len(indices):
        rng = _random.Random(sample_seed)
        indices = rng.sample(indices, n_sample)
        print(f"  Sampled {n_sample} from {len(instructions)} (sample_seed={sample_seed})")
    else:
        print(f"  Using all {len(indices)} instructions")

    return [
        {"inst": instructions[i], "persona": personas[i], "orig_acc": accuracies[i], "accs": {}, "pats": {}}
        for i in indices
    ]


# ─── Checkpoint helpers ───────────────────────────────────────────────────────

def _save_ckpt(path, data):
    try:
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, path)
    except Exception as e:
        print(f"[WARN] Checkpoint save failed: {e}", flush=True)


def _load_ckpt(path):
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


# ─── Evaluation ───────────────────────────────────────────────────────────────

def _eval_one(args):
    inst_idx, inst, persona, seed, n_rollouts = args
    acc, pat = dialogue(inst, persona if persona else None, n_rollouts=n_rollouts, seed=seed)
    return inst_idx, seed, acc, pat


def eval_all(items, seeds, n_rollouts, workers, ckpt_path, save_every=50):
    """items 전체 × seeds 평가. 체크포인트 지원."""
    tasks = [
        (i, items[i]["inst"], items[i]["persona"], seed, n_rollouts)
        for i in range(len(items))
        for seed in seeds
    ]
    total = len(tasks)

    # Resume from checkpoint
    ckpt = _load_ckpt(ckpt_path)
    for key, val in ckpt.items():
        i, seed_str = key.split("/")
        i, seed = int(i), int(seed_str)
        if i < len(items):
            items[i]["accs"][seed] = val["acc"]
            items[i]["pats"][seed] = val["pat"]

    done_keys = set(ckpt.keys())
    pending = [t for t in tasks if f"{t[0]}/{t[3]}" not in done_keys]

    if len(pending) < total:
        print(f"[RESUME] {total - len(pending)}/{total} already done.", flush=True)

    t0   = time.time()
    done = total - len(pending)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_eval_one, t): t for t in pending}
        for fut in as_completed(futures):
            inst_idx, seed, acc, pat = fut.result()
            items[inst_idx]["accs"][seed] = acc
            items[inst_idx]["pats"][seed] = pat
            done += 1

            ckpt[f"{inst_idx}/{seed}"] = {"acc": acc, "pat": pat}

            elapsed   = time.time() - t0
            processed = done - (total - len(pending))
            if processed > 0:
                remaining = (len(pending) - processed) * elapsed / processed
                rm, rs = divmod(int(remaining), 60)
            else:
                rm, rs = 0, 0

            print(
                f"[EVAL] {done}/{total}  inst={inst_idx} seed={seed}"
                f"  acc={acc:.3f}  pat={pat:.3f}  ~{rm}m{rs:02d}s remaining",
                flush=True,
            )

            if done % save_every == 0:
                _save_ckpt(ckpt_path, ckpt)
                print(f"[CKPT] Checkpoint saved ({done}/{total})", flush=True)

    _save_ckpt(ckpt_path, ckpt)
    return items


# ─── Statistics ───────────────────────────────────────────────────────────────

def _mean_over_seeds(item, key, seeds):
    vals = [item[key][s] for s in seeds if s in item[key]]
    return sum(vals) / len(vals) if vals else float("nan")


def group_stats(items, seeds):
    def _stats(vals):
        vals = [v for v in vals if v == v]
        if not vals:
            return {"mean": float("nan"), "std": float("nan"), "best": float("nan"), "worst": float("nan")}
        m    = sum(vals) / len(vals)
        std  = (sum((x - m) ** 2 for x in vals) / len(vals)) ** 0.5
        return {"mean": m, "std": std, "best": max(vals), "worst": min(vals)}

    acc_means = [_mean_over_seeds(item, "accs", seeds) for item in items]
    pat_means = [_mean_over_seeds(item, "pats", seeds) for item in items]

    per_seed_acc = {s: sum(item["accs"][s] for item in items if s in item["accs"]) /
                       max(1, sum(1 for item in items if s in item["accs"])) for s in seeds}
    per_seed_pat = {s: sum(item["pats"][s] for item in items if s in item["pats"]) /
                       max(1, sum(1 for item in items if s in item["pats"])) for s in seeds}

    return {
        "acc": {**_stats(acc_means), "per_seed": per_seed_acc, "inst_means": acc_means},
        "pat": {**_stats(pat_means), "per_seed": per_seed_pat, "inst_means": pat_means},
    }


def spearman_rho(x, y):
    n = len(x)
    if n < 2:
        return float("nan")

    def rank(lst):
        order = sorted(range(n), key=lambda i: lst[i])
        r = [0.0] * n
        for rv, idx in enumerate(order):
            r[idx] = rv + 1.0
        return r

    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / n, sum(ry) / n
    num   = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    denom = (sum((v - mx) ** 2 for v in rx) * sum((v - my) ** 2 for v in ry)) ** 0.5
    return num / denom if denom > 0 else float("nan")


def cross_seed_spearman(items, seeds):
    rhos, per_pair = [], {}
    for s1, s2 in combinations(seeds, 2):
        paired = [(item["accs"][s1], item["accs"][s2]) for item in items
                  if s1 in item["accs"] and s2 in item["accs"]]
        if not paired:
            continue
        x, y = zip(*paired)
        rho = spearman_rho(list(x), list(y))
        rhos.append(rho)
        per_pair[f"seed={s1} vs seed={s2}"] = round(rho, 4)
    mean_rho = sum(rhos) / len(rhos) if rhos else float("nan")
    return mean_rho, per_pair


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label_pkl",   default="./results/instruction_initial_label.pkl")
    parser.add_argument("--n_sample",    type=int, default=1000,
                        help="pkl에서 랜덤 샘플링할 수 (전체 사용 시 0)")
    parser.add_argument("--sample_seed", type=int, default=0)
    parser.add_argument("--seeds",       type=int, nargs="+", default=[3, 7, 42, 123])
    parser.add_argument("--n_rollouts",  type=int, default=20)
    parser.add_argument("--workers",     type=int, default=8)
    parser.add_argument("--save_every",  type=int, default=50)
    parser.add_argument("--top_n",       type=int, default=20,
                        help="결과 출력 시 상위 N개 상세 표시")
    parser.add_argument("--bottom_n",    type=int, default=20,
                        help="결과 출력 시 하위 N개 상세 표시")
    parser.add_argument("--out",         default="results/rollout_seed_variance.json")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    ckpt_path = args.out.replace(".json", ".ckpt.json")

    # ── Load ──
    print(f"Loading {args.label_pkl} ...", flush=True)
    n_sample = args.n_sample if args.n_sample > 0 else None
    items = load_samples(args.label_pkl, n_sample or 999999, args.sample_seed)
    print(f"seeds={args.seeds}  n_rollouts={args.n_rollouts}  workers={args.workers}")
    total_evals = len(items) * len(args.seeds)
    print(f"Total dialogue() calls: {len(items)} instructions × {len(args.seeds)} seeds = {total_evals}"
          f"  (× {args.n_rollouts} rollouts each)\n", flush=True)

    # ── Evaluate ──
    items = eval_all(items, args.seeds, args.n_rollouts, args.workers, ckpt_path, args.save_every)

    # ── Sort by mean acc across seeds ──
    for item in items:
        item["_mean_acc"] = _mean_over_seeds(item, "accs", args.seeds)
        item["_mean_pat"] = _mean_over_seeds(item, "pats", args.seeds)
    items_sorted = sorted(items, key=lambda x: x["_mean_acc"], reverse=True)

    top_items    = items_sorted[:args.top_n]
    bottom_items = items_sorted[-args.bottom_n:]

    top_stats    = group_stats(top_items,    args.seeds)
    bottom_stats = group_stats(bottom_items, args.seeds)
    all_stats    = group_stats(items,        args.seeds)
    gap_acc      = top_stats["acc"]["mean"] - bottom_stats["acc"]["mean"]
    gap_pat      = top_stats["pat"]["mean"] - bottom_stats["pat"]["mean"]
    mean_rho, per_pair_rho = cross_seed_spearman(items, args.seeds)

    best_item  = items_sorted[0]
    worst_item = items_sorted[-1]

    # ── Console output ──
    W = 76

    def _inst_row(item, seeds, idx):
        acc_vals = "  ".join(f"s{s}={item['accs'].get(s, float('nan')):.3f}" for s in seeds)
        pat_vals = "  ".join(f"s{s}={item['pats'].get(s, float('nan')):.3f}" for s in seeds)
        ma, mp = item["_mean_acc"], item["_mean_pat"]
        text = (item.get("inst") or "")[:65].replace("\n", " ")
        print(f"  [{idx:>3}] orig={item['orig_acc']:.3f}")
        print(f"        acc  mean={ma:.3f}  {acc_vals}")
        print(f"        pat  mean={mp:.3f}  {pat_vals}")
        print(f"        \"{text}\"")

    print("\n" + "=" * W)
    print("RESULTS SUMMARY")
    print("=" * W)

    # ── Overall ──
    print(f"\n[ALL {len(items)} instructions]")
    print(f"  acc  mean={all_stats['acc']['mean']:.3f} ± {all_stats['acc']['std']:.3f}"
          f"  best={all_stats['acc']['best']:.3f}  worst={all_stats['acc']['worst']:.3f}")
    print(f"       per-seed: " + "  ".join(f"seed={s}: {all_stats['acc']['per_seed'][s]:.3f}" for s in args.seeds))
    print(f"  pat  mean={all_stats['pat']['mean']:.3f} ± {all_stats['pat']['std']:.3f}"
          f"  best={all_stats['pat']['best']:.3f}  worst={all_stats['pat']['worst']:.3f}")
    print(f"       per-seed: " + "  ".join(f"seed={s}: {all_stats['pat']['per_seed'][s]:.3f}" for s in args.seeds))

    # ── Best / Worst single instruction ──
    print(f"\n{'─'*W}")
    print("BEST instruction  (mean acc across seeds 최고)")
    _inst_row(best_item, args.seeds, 1)
    print(f"\nWORST instruction  (mean acc across seeds 최저)")
    _inst_row(worst_item, args.seeds, len(items))

    # ── Top N ──
    print(f"\n{'─'*W}")
    print(f"TOP {args.top_n}  (mean acc 상위, 내림차순)")
    print(f"{'─'*W}")
    for i, item in enumerate(top_items):
        _inst_row(item, args.seeds, i + 1)
    print(f"\n  → acc  mean={top_stats['acc']['mean']:.3f} ± {top_stats['acc']['std']:.3f}"
          f"  per-seed: " + "  ".join(f"seed={s}: {top_stats['acc']['per_seed'][s]:.3f}" for s in args.seeds))
    print(f"  → pat  mean={top_stats['pat']['mean']:.3f} ± {top_stats['pat']['std']:.3f}"
          f"  per-seed: " + "  ".join(f"seed={s}: {top_stats['pat']['per_seed'][s]:.3f}" for s in args.seeds))

    # ── Bottom N ──
    print(f"\n{'─'*W}")
    print(f"BOTTOM {args.bottom_n}  (mean acc 하위, 오름차순)")
    print(f"{'─'*W}")
    for i, item in enumerate(bottom_items[::-1]):
        _inst_row(item, args.seeds, len(items) - i)
    print(f"\n  → acc  mean={bottom_stats['acc']['mean']:.3f} ± {bottom_stats['acc']['std']:.3f}"
          f"  per-seed: " + "  ".join(f"seed={s}: {bottom_stats['acc']['per_seed'][s]:.3f}" for s in args.seeds))
    print(f"  → pat  mean={bottom_stats['pat']['mean']:.3f} ± {bottom_stats['pat']['std']:.3f}"
          f"  per-seed: " + "  ".join(f"seed={s}: {bottom_stats['pat']['per_seed'][s]:.3f}" for s in args.seeds))

    # ── Gap & Spearman ──
    print(f"\n{'─'*W}")
    print(f"gap acc (top{args.top_n} - bottom{args.bottom_n}): {gap_acc:.3f}"
          f"  {'✓ (≥ 0.5)' if gap_acc >= 0.5 else '✗ (< 0.5 target)'}")
    print(f"gap pat (top{args.top_n} - bottom{args.bottom_n}): {gap_pat:.3f}")
    print(f"{'─'*W}")
    print("Cross-seed Spearman ρ  (전체 기준 ranking stability)")
    for pair_label, rho in per_pair_rho.items():
        print(f"  {pair_label}: {rho:.4f}")
    print(f"  mean Spearman ρ: {mean_rho:.4f}"
          f"  {'✓ (≥ 0.8)' if mean_rho >= 0.8 else '✗ (< 0.8 target)'}")
    print("=" * W)

    # ── Save JSON ──
    def _s(d):  # stringify seed keys for JSON
        return {str(k): v for k, v in d.items()}

    output = {
        "config": vars(args),
        "all_stats":    {"acc": {**all_stats["acc"],    "per_seed": _s(all_stats["acc"]["per_seed"])},
                         "pat": {**all_stats["pat"],    "per_seed": _s(all_stats["pat"]["per_seed"])}},
        "top_stats":    {"acc": {**top_stats["acc"],    "per_seed": _s(top_stats["acc"]["per_seed"])},
                         "pat": {**top_stats["pat"],    "per_seed": _s(top_stats["pat"]["per_seed"])}},
        "bottom_stats": {"acc": {**bottom_stats["acc"], "per_seed": _s(bottom_stats["acc"]["per_seed"])},
                         "pat": {**bottom_stats["pat"], "per_seed": _s(bottom_stats["pat"]["per_seed"])}},
        "gap_acc":       gap_acc,
        "gap_pat":       gap_pat,
        "spearman_mean": mean_rho,
        "spearman_per_pair": per_pair_rho,
        "items": [
            {
                "orig_acc": item["orig_acc"],
                "mean_acc": item["_mean_acc"],
                "mean_pat": item["_mean_pat"],
                "accs": _s(item["accs"]),
                "pats": _s(item["pats"]),
                "inst": item["inst"],
            }
            for item in items_sorted
        ],
    }
    with open(args.out, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved → {args.out}", flush=True)
    if os.path.isfile(ckpt_path):
        os.remove(ckpt_path)

    # ── Plot ──
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        all_means = [item["_mean"] for item in items]
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Histogram of mean acc across all 1000 instructions
        axes[0].hist(all_means, bins=30, range=(0, 1), color="steelblue", alpha=0.8, edgecolor="white")
        axes[0].axvline(top_stats["mean"],    color="green",  linestyle="--", label=f"top{args.top_n} mean={top_stats['mean']:.3f}")
        axes[0].axvline(bottom_stats["mean"], color="red",    linestyle="--", label=f"bot{args.bottom_n} mean={bottom_stats['mean']:.3f}")
        axes[0].set_xlabel("Mean acc across seeds")
        axes[0].set_ylabel("Count")
        axes[0].set_title(f"Distribution of {len(items)} instructions  (gap={gap:.3f})")
        axes[0].legend()

        # Per-seed mean bar: top vs bottom
        x = range(len(args.seeds))
        w = 0.35
        axes[1].bar([i - w/2 for i in x], [top_stats["per_seed"][s]    for s in args.seeds], w,
                    label=f"top{args.top_n}", color="steelblue", alpha=0.8)
        axes[1].bar([i + w/2 for i in x], [bottom_stats["per_seed"][s] for s in args.seeds], w,
                    label=f"bottom{args.bottom_n}", color="firebrick", alpha=0.8)
        axes[1].set_xticks(list(x))
        axes[1].set_xticklabels([f"seed={s}" for s in args.seeds])
        axes[1].set_ylim(0, 1)
        axes[1].set_ylabel("Mean accuracy")
        axes[1].set_title(f"Top vs Bottom per seed  (mean ρ={mean_rho:.3f})")
        axes[1].legend()

        fig.suptitle(f"Rollout seed variance  (n={len(items)}, seeds={args.seeds}, n_rollouts={args.n_rollouts})")
        plt.tight_layout()
        plot_path = args.out.replace(".json", ".png")
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"Plot saved → {plot_path}", flush=True)
    except Exception as e:
        print(f"[WARN] Plotting failed: {e}", flush=True)


if __name__ == "__main__":
    main()
