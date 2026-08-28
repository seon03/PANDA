"""
analyze_base_per_patient.py

eval_base_per_patient.py 결과(base_per_patient.json)를 읽어
질병별 / 환자별 분포 및 분산 테이블 출력.

Usage:
    python analyze_base_per_patient.py --json results/base_per_patient.json
"""

import argparse
import json
import math
import os
from collections import defaultdict

DISEASES = [
    "Intestinal obstruction",
    "Pneumonia",
    "Urinary tract infection",
    "Myocardial infarction",
    "Cerebral infarction",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--json",    default="results/base_per_patient.json")
    p.add_argument("--out_dir", default="results")
    return p.parse_args()


def wilson_ci(n_correct, n_total, z=1.96):
    """Wilson score interval for a proportion."""
    if n_total == 0:
        return 0.0, 0.0
    p = n_correct / n_total
    denom = 1 + z ** 2 / n_total
    centre = (p + z ** 2 / (2 * n_total)) / denom
    half   = (z * math.sqrt(p * (1 - p) / n_total + z ** 2 / (4 * n_total ** 2))) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def print_table(headers, rows, col_widths=None):
    """Simple fixed-width table printer."""
    if col_widths is None:
        col_widths = [max(len(str(r[i])) for r in ([headers] + rows)) + 2
                      for i in range(len(headers))]
    sep = "+" + "+".join("-" * w for w in col_widths) + "+"
    def fmt_row(row):
        return "|" + "|".join(f" {str(c):<{w-1}}" for c, w in zip(row, col_widths)) + "|"

    print(sep)
    print(fmt_row(headers))
    print(sep)
    for row in rows:
        print(fmt_row(row))
    print(sep)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.json, encoding="utf-8") as f:
        data = json.load(f)

    records = data["records"]

    # ── 질병별 그룹핑 ────────────────────────────────────────────────────
    by_disease = defaultdict(list)
    for r in records:
        if r["correct"] != "ERROR":
            by_disease[r["diagnosis"]].append(r)

    # ── [TABLE 1] 질병별 분포 & 분산 ────────────────────────────────────
    print("\n" + "=" * 80)
    print("  [TABLE 1] 질병별 분포 & 분산  (n_rollouts=1 per patient, binary outcome)")
    print("=" * 80)

    headers1 = ["Disease", "N", "Correct", "Acc(%)", "Variance", "Std", "95% CI (Wilson)"]
    col_w1   = [32, 5, 9, 9, 10, 8, 22]
    rows1    = []
    disease_stats = {}

    for disease in DISEASES:
        recs = by_disease.get(disease, [])
        n    = len(recs)
        if n == 0:
            rows1.append([disease, 0, "-", "-", "-", "-", "-"])
            continue
        n_ok = sum(1 for r in recs if r["correct"] == "Y")
        p    = n_ok / n
        var  = p * (1 - p)
        std  = math.sqrt(var)
        lo, hi = wilson_ci(n_ok, n)
        rows1.append([
            disease,
            n,
            n_ok,
            f"{p*100:.1f}%",
            f"{var:.4f}",
            f"{std:.4f}",
            f"[{lo*100:.1f}%, {hi*100:.1f}%]",
        ])
        disease_stats[disease] = {"n": n, "n_correct": n_ok, "acc": p, "var": var, "std": std, "ci": (lo, hi)}

    # overall
    all_recs = [r for recs in by_disease.values() for r in recs]
    n_all    = len(all_recs)
    n_ok_all = sum(1 for r in all_recs if r["correct"] == "Y")
    p_all    = n_ok_all / n_all if n_all else 0
    var_all  = p_all * (1 - p_all)
    lo_all, hi_all = wilson_ci(n_ok_all, n_all)
    rows1.append([
        "── OVERALL ──",
        n_all,
        n_ok_all,
        f"{p_all*100:.1f}%",
        f"{var_all:.4f}",
        f"{math.sqrt(var_all):.4f}",
        f"[{lo_all*100:.1f}%, {hi_all*100:.1f}%]",
    ])

    print_table(headers1, rows1, col_widths=col_w1)
    print(f"\n  * Variance = p×(1-p)  (binary Bernoulli variance for each disease group)")
    print(f"  * 95% CI via Wilson score interval\n")

    # ── [TABLE 2] 환자별 상세 결과 (질병별 그룹) ────────────────────────
    print("\n" + "=" * 80)
    print("  [TABLE 2] 환자별 상세 결과 (질병별 정렬)")
    print("=" * 80)

    for disease in DISEASES:
        recs = by_disease.get(disease, [])
        if not recs:
            continue

        n_ok = sum(1 for r in recs if r["correct"] == "Y")
        print(f"\n  ── {disease}  ({n_ok}/{len(recs)} correct,  acc={n_ok/len(recs)*100:.1f}%) ──")

        headers2 = ["#", "hadm_id", "Age", "Sex", "Correct", "Predicted diagnosis"]
        col_w2   = [4, 10, 5, 5, 9, 50]
        rows2    = []
        for i, r in enumerate(sorted(recs, key=lambda x: x["correct"] != "Y"), 1):
            pred = r.get("pred_diagnosis", "")[:47]
            rows2.append([
                i,
                r.get("hadm_id", ""),
                r.get("age", ""),
                r.get("gender", ""),
                r["correct"],
                pred,
            ])
        print_table(headers2, rows2, col_widths=col_w2)

    # ── [TABLE 3] 오답 패턴 분석 ─────────────────────────────────────────
    print("\n" + "=" * 80)
    print("  [TABLE 3] 오답 환자 — 어떤 진단으로 오분류됐나?")
    print("=" * 80)

    for disease in DISEASES:
        wrong = [r for r in by_disease.get(disease, []) if r["correct"] == "N"]
        if not wrong:
            print(f"\n  {disease}: 오답 없음 (100% correct)")
            continue
        from collections import Counter
        pred_counts = Counter(r.get("pred_diagnosis", "(empty)").strip() for r in wrong)
        print(f"\n  {disease}  ({len(wrong)}명 오답)")
        headers3 = ["Predicted (wrong)", "Count"]
        col_w3   = [60, 7]
        rows3    = [[pred[:57], cnt] for pred, cnt in pred_counts.most_common()]
        print_table(headers3, rows3, col_widths=col_w3)

    # ── 플롯 저장 ─────────────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # ── 左: 질병별 acc + 95% CI ──────────────────────────────────────
        ax = axes[0]
        labels = [d for d in DISEASES if d in disease_stats]
        accs   = [disease_stats[d]["acc"] for d in labels]
        lo_arr = [disease_stats[d]["acc"] - disease_stats[d]["ci"][0] for d in labels]
        hi_arr = [disease_stats[d]["ci"][1] - disease_stats[d]["acc"] for d in labels]
        x = np.arange(len(labels))

        ax.bar(x, accs, color="steelblue", alpha=0.75,
               yerr=[lo_arr, hi_arr], capsize=5, ecolor="black")
        ax.axhline(p_all, color="red", linestyle="--", linewidth=1, label=f"overall={p_all:.3f}")
        ax.set_xticks(x)
        ax.set_xticklabels([l.replace(" ", "\n") for l in labels], fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Accuracy")
        ax.set_title("Accuracy by Disease\n(base prompt, 1 rollout/patient, 95% CI Wilson)")
        ax.legend(fontsize=9)
        for xi, (acc_v, d) in enumerate(zip(accs, labels)):
            n = disease_stats[d]["n"]
            ax.text(xi, acc_v + lo_arr[xi] + 0.03, f"n={n}", ha="center", fontsize=8)

        # ── 右: 질병별 분산 bar ───────────────────────────────────────────
        ax2 = axes[1]
        vars_ = [disease_stats[d]["var"] for d in labels]
        bars  = ax2.bar(x, vars_, color="coral", alpha=0.75)
        ax2.set_xticks(x)
        ax2.set_xticklabels([l.replace(" ", "\n") for l in labels], fontsize=9)
        ax2.set_ylim(0, 0.30)
        ax2.set_ylabel("Variance  p×(1-p)")
        ax2.set_title("Bernoulli Variance by Disease\n(higher = more uncertainty)")
        for bar, v in zip(bars, vars_):
            ax2.text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.005,
                     f"{v:.4f}", ha="center", fontsize=8)

        plt.tight_layout()
        plot_path = os.path.join(args.out_dir, "base_per_patient_analysis.png")
        plt.savefig(plot_path, dpi=150)
        print(f"\nPlot saved → {plot_path}")
    except Exception as e:
        print(f"\nPlot skipped: {e}")


if __name__ == "__main__":
    main()
