"""
plot_reward_dist.py
===================
Plots the reward distribution from a labeled pkl file.

Usage:
  python plot_reward_dist.py
  python plot_reward_dist.py --pkl ./results/instruction_initial_label.pkl
  python plot_reward_dist.py --pkl ./results/instruction_initial_label.pkl --out ./results/reward_dist.png
"""

import argparse
import pickle
import os
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_data(pkl_path):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    acc = np.array(data["accuracy"], dtype=float)
    pat = np.array(data["patient_reward"], dtype=float)
    return acc, pat


def print_stats(name, values):
    print(f"{name}:")
    print(f"  N      : {len(values)}")
    print(f"  Mean   : {np.mean(values):.4f}")
    print(f"  Std    : {np.std(values):.4f}")
    print(f"  Min    : {np.min(values):.4f}")
    print(f"  Max    : {np.max(values):.4f}")
    print(f"  Median : {np.median(values):.4f}")
    print(f"  <0.3   : {(values < 0.3).sum()} ({(values < 0.3).mean()*100:.1f}%)")
    print(f"  >=0.7  : {(values >= 0.7).sum()} ({(values >= 0.7).mean()*100:.1f}%)")


def plot(acc, pat, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # --- Row 1: Histograms ---
    ax = axes[0, 0]
    ax.hist(acc, bins=40, range=(0, 1), color="#4C72B0", edgecolor="white", linewidth=0.4)
    ax.axvline(np.mean(acc), color="red", linestyle="--", linewidth=1.5, label=f"mean={np.mean(acc):.3f}")
    ax.axvline(np.median(acc), color="orange", linestyle=":", linewidth=1.5, label=f"median={np.median(acc):.3f}")
    ax.set_title("Accuracy Distribution", fontsize=13)
    ax.set_xlabel("Score")
    ax.set_ylabel("Count")
    ax.set_xlim(0, 1)
    ax.legend()

    ax = axes[0, 1]
    ax.hist(pat, bins=40, range=(0, 1), color="#55A868", edgecolor="white", linewidth=0.4)
    ax.axvline(np.mean(pat), color="red", linestyle="--", linewidth=1.5, label=f"mean={np.mean(pat):.3f}")
    ax.axvline(np.median(pat), color="orange", linestyle=":", linewidth=1.5, label=f"median={np.median(pat):.3f}")
    ax.set_title("Patient Satisfaction Distribution", fontsize=13)
    ax.set_xlabel("Score")
    ax.set_ylabel("Count")
    ax.set_xlim(0, 1)
    ax.legend()

    # --- Row 2: Scatter + Joint histogram ---
    ax = axes[1, 0]
    ax.scatter(acc, pat, alpha=0.08, s=4, color="#404040")
    ax.set_xlabel("Accuracy")
    ax.set_ylabel("Patient Satisfaction")
    ax.set_title("Accuracy vs Patient Satisfaction", fontsize=13)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    corr = np.corrcoef(acc, pat)[0, 1]
    ax.text(0.05, 0.95, f"Pearson r = {corr:.3f}", transform=ax.transAxes,
            va="top", fontsize=10, color="red")

    ax = axes[1, 1]
    combined = (acc + pat) / 2
    ax.hist(combined, bins=40, range=(0, 1), color="#C44E52", edgecolor="white", linewidth=0.4)
    ax.axvline(np.mean(combined), color="red", linestyle="--", linewidth=1.5, label=f"mean={np.mean(combined):.3f}")
    ax.axvline(np.median(combined), color="orange", linestyle=":", linewidth=1.5, label=f"median={np.median(combined):.3f}")
    ax.set_title("Combined Reward ((acc + pat) / 2)", fontsize=13)
    ax.set_xlabel("Score")
    ax.set_ylabel("Count")
    ax.set_xlim(0, 1)
    ax.legend()

    fig.suptitle(
        f"Reward Distribution  (N={len(acc):,})",
        fontsize=15, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nPlot saved -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl", default="./results/instruction_initial_label.pkl")
    parser.add_argument("--out", default="./results/reward_dist.png")
    args = parser.parse_args()

    print(f"Loading: {args.pkl}")
    acc, pat = load_data(args.pkl)

    print_stats("Accuracy", acc)
    print()
    print_stats("Patient Satisfaction", pat)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    plot(acc, pat, args.out)


if __name__ == "__main__":
    main()
