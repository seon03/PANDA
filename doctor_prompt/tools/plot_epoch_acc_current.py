#!/usr/bin/env python3
"""
Current run (RUN_TAG=0717) epoch accuracy plot — epoch 0 (base) and epoch 1 (inner epoch 1).
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

data = [
    (0, 0.4825),  # base
    (1, 0.4744),  # inner epoch 1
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
ax.set_title("Diagnosis Accuracy per Epoch — Current Run (0717)", fontsize=13)
ax.set_xticks(xs)
ax.set_xticklabels(["0 (base)", "1"])
ax.set_ylim(0.40, 0.55)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=9, loc="lower right")

plt.tight_layout()
out_path = "results/epoch_acc_plot_current_0717.png"
plt.savefig(out_path, dpi=150)
plt.close()
print(f"Saved → {out_path}")
