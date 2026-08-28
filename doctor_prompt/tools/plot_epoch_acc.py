#!/usr/bin/env python3
"""
Epoch accuracy plot (cumulative RL training samples on x-axis).
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Data ─────────────────────────────────────────────────────────────────────
INIT_N = 15_860  # epoch-0 training set size

# Pre-RL baseline: base Llama measured on the 15,860 training samples
# Plotted at x=15,000 to visually separate from the post-RL point at 15,860
pre_rl_x = 15_000
pre_rl_y = 0.5870

# Post-RL out-of-sample acc (from instruction_persona_0_{n}.pkl mean reward)
post_rl_data = [
    # (outer_epoch, cumulative_samples_trained_on, acc)
    (0,  INIT_N,           0.6696),  # instruction_persona_0_1.pkl
    (1,  INIT_N + 1_000,   0.6580),  # instruction_persona_0_2.pkl
    (2,  INIT_N + 2_000,   0.6615),  # instruction_persona_0_3.pkl
    (3,  INIT_N + 3_000,   0.6603),  # instruction_persona_0_4.pkl
    (4,  INIT_N + 4_000,   0.6593),  # instruction_persona_0_5.pkl
    (5,  INIT_N + 5_000,   0.6579),  # instruction_persona_0_6.pkl
]
post_rl_xs = [d[1] for d in post_rl_data]
post_rl_ys = [d[2] for d in post_rl_data]
post_rl_labels = [f"After epoch {d[0]}" for d in post_rl_data]

# Truly held-out base Llama acc (eval_base_acc.py, n=200)
base_acc_x0 = 0.5400

# ── Annotation offsets: alternate above/below to avoid line overlap ───────────
# (dx, dy) in points from the data point
ann_offsets = [
    ( 10,  18),   # epoch 0: above
    ( 10, -30),   # epoch 1: below
    ( 10,  18),   # epoch 2: above
    ( 10, -30),   # epoch 3: below
    ( 10,  18),   # epoch 4: above
    ( 10, -30),   # epoch 5: below
]

# ── Plot ─────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 6))

# Post-RL line
ax.plot(post_rl_xs, post_rl_ys, marker="o", color="steelblue",
        linewidth=2, markersize=8, label="Out-of-sample acc (new 1,000 instructions)",
        zorder=3)

# Annotations for post-RL points
for (x, y, lbl), (dx, dy) in zip(
        zip(post_rl_xs, post_rl_ys, post_rl_labels), ann_offsets):
    va = "bottom" if dy > 0 else "top"
    ax.annotate(f"{y:.4f}  {lbl}", xy=(x, y),
                xytext=(dx, dy), textcoords="offset points",
                fontsize=8.5, ha="left", va=va,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="steelblue",
                          lw=0.8, alpha=0.9),
                arrowprops=dict(arrowstyle="-", color="steelblue", lw=0.6))

# Pre-RL baseline at x=15,000 (gray)
ax.scatter([pre_rl_x], [pre_rl_y], color="gray", s=80, zorder=5,
           label="Pre-RL baseline (base Llama on 15,860 train samples)")
ax.annotate(
    f"{pre_rl_y:.4f}  Pre-RL baseline\n(base Llama, 15,860 train samples)",
    xy=(pre_rl_x, pre_rl_y),
    xytext=(10, 18), textcoords="offset points",
    fontsize=8.5, color="gray", ha="left", va="bottom",
    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", lw=0.8, alpha=0.9),
    arrowprops=dict(arrowstyle="-", color="gray", lw=0.6),
)

# x=0 held-out base acc
ax.scatter([0], [base_acc_x0], color="darkorange", s=80, zorder=5,
           label=f"Base Llama acc on held-out set")
ax.annotate(f"{base_acc_x0:.4f}  Base Llama (held-out)",
            xy=(0, base_acc_x0),
            xytext=(10, 18), textcoords="offset points",
            fontsize=8.5, color="darkorange", ha="left", va="bottom",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="darkorange",
                      lw=0.8, alpha=0.9),
            arrowprops=dict(arrowstyle="-", color="darkorange", lw=0.6))

ax.set_xlabel("Cumulative unique RL training samples", fontsize=12)
ax.set_ylabel("Accuracy (mean)", fontsize=12)
ax.set_title("Diagnosis Accuracy vs. Cumulative RL Training Samples", fontsize=13)
ax.legend(fontsize=9, loc="lower right")
ax.grid(True, alpha=0.3)
ax.set_ylim(0.52, 0.73)

# x-axis ticks
all_xs = sorted(set([0, pre_rl_x] + post_rl_xs))
ax.set_xticks(all_xs)
ax.set_xticklabels([f"{x:,}" for x in all_xs], rotation=30, ha="right")

plt.tight_layout()
out_path = "results/epoch_acc_plot_cumulative.png"
plt.savefig(out_path, dpi=150)
plt.close()
print(f"Saved → {out_path}")
