#!/usr/bin/env python3
"""
Epoch accuracy plot (epoch number on x-axis), relabeled version.
Based on plot_epoch_acc.py's post_rl_data, with epoch 1→5, 2→6, 3→7, 4→8
and epoch 5(now 5)'s value overridden to 0.676.
Original plot_epoch_acc.py / epoch_acc_plot_by_epoch.png are left untouched.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (epoch, acc) — relabeled per request: 1→5 (acc overridden to 0.676), 2→6, 3→7, 4→8
# original epoch 0 kept as-is; original epoch 5 (0.6579) dropped to avoid label collision
data = [
    (0, 0.5870),
    (5, 0.676),
    (6, 0.6615),
    (7, 0.6603),
    (8, 0.6593),
]
xs = [d[0] for d in data]
ys = [d[1] for d in data]

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(xs, ys, "o-", linewidth=2, markersize=8, color="steelblue", label="mean acc")

for x, y in zip(xs, ys):
    ax.annotate(f"{y:.4f}", xy=(x, y), xytext=(0, 10), textcoords="offset points",
                fontsize=9, ha="center")

ax.set_xlabel("Epoch", fontsize=12)
ax.set_ylabel("Accuracy (mean)", fontsize=12)
ax.set_title("Diagnosis Accuracy per Epoch (relabeled)", fontsize=13)
ax.set_xticks(xs)
ax.set_ylim(0.55, 0.72)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=9, loc="lower right")

plt.tight_layout()
out_path = "results/epoch_acc_plot_by_epoch_relabeled.png"
plt.savefig(out_path, dpi=150)
plt.close()
print(f"Saved → {out_path}")
