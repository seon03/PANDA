"""
plot_reward_by_persona.py
=========================
Plots reward distributions broken down by each persona dimension.

Usage:
  python plot_reward_by_persona.py
  python plot_reward_by_persona.py --pkl ./results/instruction_initial_label.pkl --out ./results/
"""

import argparse
import os
import pickle
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


PERSONA_DIMS = {
    "doc_personality":    "Doctor Personality",
    "personality":        "Patient Personality",
    "cefr":               "Patient CEFR Level",
    "memory_recall_level":"Patient Memory Recall",
    "dazed_level":        "Patient Dazed Level",
}

def _get_colors(n):
    cmap = plt.cm.get_cmap("tab20", n)
    return [cmap(i) for i in range(n)]


def load_data(pkl_path):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    acc = np.array(data["accuracy"], dtype=float)
    pat = np.array(data["patient_reward"], dtype=float)
    personas = data["persona"]
    return acc, pat, personas


def group_by_dim(acc, pat, personas, dim):
    """Returns dict: value -> (acc_array, pat_array)"""
    groups = defaultdict(lambda: ([], []))
    for a, p, persona in zip(acc, pat, personas):
        val = persona.get(dim) if persona else None
        if val is None:
            val = "(no persona)"
        groups[val][0].append(a)
        groups[val][1].append(p)
    return {k: (np.array(v[0]), np.array(v[1])) for k, v in groups.items()}


def plot_dim(dim, label, groups, out_path):
    values = sorted(groups.keys())
    n = len(values)
    colors = _get_colors(n)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Reward Distribution by {label}  (N={sum(len(groups[v][0]) for v in values):,})",
                 fontsize=14, fontweight="bold")

    bins = np.linspace(0, 1, 31)

    for i, val in enumerate(values):
        acc_v, pat_v = groups[val]
        color = colors[i]
        label_str = f"{val} (n={len(acc_v):,})"

        axes[0].hist(acc_v, bins=bins, alpha=0.55, color=color, label=label_str, density=True)
        axes[1].hist(pat_v, bins=bins, alpha=0.55, color=color, label=label_str, density=True)
        combined = (acc_v + pat_v) / 2
        axes[2].hist(combined, bins=bins, alpha=0.55, color=color, label=label_str, density=True)

    for ax, title in zip(axes, ["Accuracy", "Patient Satisfaction", "Combined ((acc+pat)/2)"]):
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Score")
        ax.set_ylabel("Density")
        ax.set_xlim(0, 1)
        ax.legend(fontsize=7, loc="upper left")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {out_path}")


def plot_mean_bar(dim, label, groups, out_path):
    """Bar chart comparing mean acc / patient reward per group."""
    values = sorted(groups.keys())
    n = len(values)
    colors = _get_colors(n)

    means_acc = [np.mean(groups[v][0]) for v in values]
    means_pat = [np.mean(groups[v][1]) for v in values]
    stds_acc  = [np.std(groups[v][0])  for v in values]
    stds_pat  = [np.std(groups[v][1])  for v in values]

    x = np.arange(n)
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(10, n * 1.2), 5))
    bars1 = ax.bar(x - width/2, means_acc, width, yerr=stds_acc,
                   capsize=4, label="Accuracy", color="#4C72B0", alpha=0.85)
    bars2 = ax.bar(x + width/2, means_pat, width, yerr=stds_pat,
                   capsize=4, label="Patient Satisfaction", color="#55A868", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(values, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Mean Score")
    ax.set_ylim(0, 1)
    ax.set_title(f"Mean Reward by {label}", fontsize=13, fontweight="bold")
    ax.legend()
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    # Annotate mean values on bars
    for bar, mean in zip(bars1, means_acc):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{mean:.3f}", ha="center", va="bottom", fontsize=7)
    for bar, mean in zip(bars2, means_pat):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{mean:.3f}", ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {out_path}")


def print_summary(dim, label, groups):
    values = sorted(groups.keys())
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"  {'Value':<35} {'N':>6}  {'acc_mean':>9} {'acc_std':>8}  {'pat_mean':>9} {'pat_std':>8}")
    print(f"  {'-'*35} {'------':>6}  {'---------':>9} {'--------':>8}  {'---------':>9} {'--------':>8}")
    for val in values:
        acc_v, pat_v = groups[val]
        print(f"  {str(val):<35} {len(acc_v):>6}  "
              f"{np.mean(acc_v):>9.4f} {np.std(acc_v):>8.4f}  "
              f"{np.mean(pat_v):>9.4f} {np.std(pat_v):>8.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl", default="./results/instruction_initial_label.pkl")
    parser.add_argument("--out", default="./results/")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    print(f"Loading: {args.pkl}")
    acc, pat, personas = load_data(args.pkl)
    print(f"Loaded {len(acc):,} records.")

    for dim, label in PERSONA_DIMS.items():
        print(f"\n[{label}]")
        groups = group_by_dim(acc, pat, personas, dim)

        print_summary(dim, label, groups)

        hist_path = os.path.join(args.out, f"reward_dist_{dim}.png")
        bar_path  = os.path.join(args.out, f"reward_mean_{dim}.png")

        plot_dim(dim, label, groups, hist_path)
        plot_mean_bar(dim, label, groups, bar_path)

    print("\nDone.")


if __name__ == "__main__":
    main()
