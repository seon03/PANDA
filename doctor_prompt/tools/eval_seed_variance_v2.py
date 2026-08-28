#!/usr/bin/env python3
"""
eval_seed_variance_v2.py
========================
Rollout seed variance experiment.

고정된 1000개 prompt에 대해 20개의 서로 다른 rollout seed로 각 1회씩 실행하여
seed에 따라 acc가 얼마나 달라지는지 측정.

v1과의 차이:
  v1: sample_seed를 바꿔가며 어떤 1000개 prompt를 뽑느냐에 따른 분산
  v2: 고정된 1000개 prompt로, rollout_seed를 바꿔가며 acc 분산 측정

Usage:
  python eval_seed_variance_v2.py \
      --n_samples 1000 \
      --rollout_seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 \
      --temperature 0.8 \
      --workers 8 \
      --out results/seed_variance_v2.json

Smoke test:
  python eval_seed_variance_v2.py --n_samples 5 --rollout_seeds 0 1 2
"""

import argparse
import json
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import sys
sys.path.insert(0, os.path.dirname(__file__))
from run_rollout_reward import dialogue


def load_fixed_samples(pkl_path: str, n: int):
    """항상 동일한 n개를 반환 (앞에서부터 순서대로)."""
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    instructions = data["instructions"][:n]
    personas     = data["persona"][:n]
    return list(zip(instructions, personas))


def _single_rollout(inst, persona, seed, temperature, vllm_port):
    try:
        a, _ = dialogue(inst, persona, n_rollouts=1, seed=seed,
                        temperature=temperature, vllm_port=vllm_port)
        return int(round(a))
    except Exception as e:
        print(f"[WARN] single rollout seed={seed}: {e}", flush=True)
        return None


def eval_one(args):
    idx, inst, persona, rollout_seed, temperature, vllm_port, n_rollouts = args
    effective_persona = persona if persona else None
    seeds = [rollout_seed * 1000 + r if rollout_seed is not None else r
             for r in range(n_rollouts)]
    with ThreadPoolExecutor(max_workers=n_rollouts) as inner_pool:
        results = list(inner_pool.map(
            lambda s: _single_rollout(inst, effective_persona, s, temperature, vllm_port),
            seeds,
        ))
    individual = [r for r in results if r is not None]
    if not individual:
        return idx, 0.0, 0.0, []
    acc = sum(individual) / len(individual)
    return idx, acc, 0.0, individual


def save_ckpt(ckpt_path, data):
    try:
        tmp = ckpt_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, ckpt_path)
    except Exception as e:
        print(f"[WARN] Checkpoint save failed: {e}", flush=True)


def load_ckpt(ckpt_path):
    if not os.path.isfile(ckpt_path):
        return {}
    with open(ckpt_path) as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.items()}


def eval_samples_for_seed(samples, rollout_seed, temperature, workers,
                           ckpt, ckpt_path, vllm_port="8000", save_every=50, n_rollouts=1):
    """한 rollout_seed에 대해 전체 samples 평가."""
    n           = len(samples)
    prev        = ckpt.get(rollout_seed, {})
    accs        = prev.get("accs", [None] * n)
    pats        = prev.get("pats", [None] * n)
    individuals = prev.get("individuals", [None] * n)
    done_idxs   = {i for i, v in enumerate(accs) if v is not None}

    if done_idxs:
        print(f"  Resumed: {len(done_idxs)}/{n} already done.", flush=True)

    t0   = time.time()
    done = len(done_idxs)

    tasks = [
        (i, inst, persona, rollout_seed, temperature, vllm_port, n_rollouts)
        for i, (inst, persona) in enumerate(samples)
        if i not in done_idxs
    ]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(eval_one, t): t[0] for t in tasks}
        for fut in as_completed(futures):
            idx, acc, pat, indiv = fut.result()
            accs[idx]        = acc
            pats[idx]        = pat
            individuals[idx] = indiv
            done += 1
            elapsed   = time.time() - t0
            remaining = (n - done) / (done / elapsed) if done > 0 else 0
            rm, rs    = divmod(int(remaining), 60)
            print(
                f"  [rollout_seed={rollout_seed}] {done}/{n}"
                f"  acc={acc:.3f}  pat={pat:.3f}"
                f"  ~{rm}m{rs:02d}s remaining",
                flush=True,
            )
            if done % save_every == 0:
                ckpt[rollout_seed] = {"accs": accs, "pats": pats, "individuals": individuals}
                save_ckpt(ckpt_path, ckpt)

    ckpt[rollout_seed] = {"accs": accs, "pats": pats, "individuals": individuals}
    save_ckpt(ckpt_path, ckpt)

    return accs, pats, individuals


def stats(values):
    v    = [x for x in values if x is not None]
    mean = sum(v) / len(v)
    return {
        "mean": mean,
        "std":  (sum((x - mean) ** 2 for x in v) / len(v)) ** 0.5,
        "min":  min(v),
        "max":  max(v),
    }


def per_prompt_stats(results, rollout_seeds, n_samples):
    """prompt별로 seed에 따른 acc 분산 계산."""
    per_prompt = []
    for i in range(n_samples):
        accs = [results[s]["accs"][i] for s in rollout_seeds
                if results[s]["accs"][i] is not None]
        if not accs:
            continue
        mean = sum(accs) / len(accs)
        std  = (sum((x - mean) ** 2 for x in accs) / len(accs)) ** 0.5
        per_prompt.append({"idx": i, "mean": mean, "std": std,
                           "min": min(accs), "max": max(accs),
                           "accs": accs})
    return per_prompt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl",           default="./test_outputs/instruction_initial.pkl")
    parser.add_argument("--n_samples",     type=int, default=1000)
    parser.add_argument("--rollout_seeds", type=int, nargs="+",
                        default=[42, 137, 256, 512, 777, 1024, 1337, 2048, 3141, 4096,
                                 5000, 6174, 7777, 8192, 9999, 11111, 22222, 33333, 44444, 55555],
                        help="Rollout seeds to sweep (default: 20 spread-out values)")
    parser.add_argument("--n_rollouts",    type=int, default=1)
    parser.add_argument("--temperature",   type=float, default=0.8)
    parser.add_argument("--workers",       type=int, default=8)
    parser.add_argument("--save_every",    type=int, default=50)
    parser.add_argument("--vllm_port",     default="8000")
    parser.add_argument("--out",           default="results/seed_variance_v2.json")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    ckpt_path = args.out.replace(".json", ".ckpt.json")

    print(f"Loading {args.n_samples} fixed prompts from {args.pkl}", flush=True)
    samples = load_fixed_samples(args.pkl, args.n_samples)
    print(f"Loaded {len(samples)} prompts.", flush=True)

    ckpt    = load_ckpt(ckpt_path)
    results = {}

    for rollout_seed in args.rollout_seeds:
        print(
            f"\n=== rollout_seed={rollout_seed} | n_samples={args.n_samples} ===",
            flush=True,
        )
        accs, pats, individuals = eval_samples_for_seed(
            samples, rollout_seed, args.temperature,
            args.workers, ckpt, ckpt_path, args.vllm_port, args.save_every,
            n_rollouts=args.n_rollouts,
        )
        results[rollout_seed] = {"accs": accs, "pats": pats, "individuals": individuals}

        s = stats(accs)
        print(
            f"rollout_seed={rollout_seed}  "
            f"acc mean={s['mean']:.3f}  std={s['std']:.3f}  "
            f"min={s['min']:.3f}  max={s['max']:.3f}",
            flush=True,
        )

    # seed간 acc 통계
    print("\n=== Per-seed Summary ===")
    print(f"{'seed':>6}  {'acc_mean':>8}  {'acc_std':>8}  {'acc_min':>8}  {'acc_max':>8}")
    for s in args.rollout_seeds:
        st = stats(results[s]["accs"])
        print(f"{s:>6}  {st['mean']:>8.3f}  {st['std']:>8.3f}  "
              f"{st['min']:>8.3f}  {st['max']:>8.3f}")

    # prompt별 seed 분산
    per_prompt = per_prompt_stats(results, args.rollout_seeds, args.n_samples)
    stds = [p["std"] for p in per_prompt]
    mean_std = sum(stds) / len(stds)
    print(f"\n=== Per-prompt seed variance ===")
    print(f"  prompt당 평균 std: {mean_std:.4f}")
    print(f"  std 분포: min={min(stds):.4f}  max={max(stds):.4f}  "
          f"mean={mean_std:.4f}")

    # JSON 저장
    with open(args.out, "w") as f:
        json.dump({
            "config":     vars(args),
            "per_seed":   {str(k): v for k, v in results.items()},
            "per_prompt": per_prompt,
        }, f, indent=2)
    print(f"\nSaved → {args.out}", flush=True)

    if os.path.isfile(ckpt_path):
        os.remove(ckpt_path)

    # Plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # 1) seed별 acc 분포 (boxplot)
        seed_accs = [results[s]["accs"] for s in args.rollout_seeds]
        axes[0].boxplot(seed_accs, labels=args.rollout_seeds)
        axes[0].set_xlabel("Rollout Seed")
        axes[0].set_ylabel("Accuracy")
        axes[0].set_title("Acc Distribution per Seed")
        axes[0].tick_params(axis="x", rotation=45)

        # 2) seed별 평균 acc 추이
        means = [stats(results[s]["accs"])["mean"] for s in args.rollout_seeds]
        axes[1].plot(args.rollout_seeds, means, marker="o")
        axes[1].set_xlabel("Rollout Seed")
        axes[1].set_ylabel("Mean Accuracy")
        axes[1].set_title("Mean Acc by Seed")
        axes[1].set_ylim(0, 1)

        # 3) prompt별 seed std 히스토그램
        axes[2].hist(stds, bins=30, edgecolor="black")
        axes[2].axvline(mean_std, color="red", linestyle="--",
                        label=f"mean std={mean_std:.3f}")
        axes[2].set_xlabel("Std across Seeds")
        axes[2].set_ylabel("# Prompts")
        axes[2].set_title("Per-prompt Seed Variance")
        axes[2].legend()

        fig.suptitle(
            f"Rollout Seed Variance  (n_prompts={args.n_samples}, "
            f"n_seeds={len(args.rollout_seeds)})"
        )
        plt.tight_layout()

        plot_path = args.out.replace(".json", ".png")
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"Plot saved → {plot_path}", flush=True)

    except Exception as e:
        print(f"[WARN] Plotting failed: {e}", flush=True)


if __name__ == "__main__":
    main()
