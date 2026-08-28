"""
analyze_disease_acc.py

eval_by_disease.py 결과(disease_acc.json)를 분석:
  1. 질병별 top/bottom instruction 텍스트 출력
  2. Cross-disease 상관관계 히트맵
  3. 질병별 high-acc instruction 키워드 빈도 분석

Usage:
    python analyze_disease_acc.py --json results/disease_acc.json
"""

import argparse
import json
import re
from collections import Counter, defaultdict

DISEASES = [
    "Intestinal obstruction",
    "Pneumonia",
    "Urinary tract infection",
    "Myocardial infarction",
    "Cerebral infarction",
]

DISEASE_SHORT = {
    "Intestinal obstruction":  "Intestinal\nobstruction",
    "Pneumonia":               "Pneumonia",
    "Urinary tract infection": "UTI",
    "Myocardial infarction":   "Myocardial\ninfarction",
    "Cerebral infarction":     "Cerebral\ninfarction",
}

STOPWORDS = {
    "the","a","an","to","of","and","or","in","is","are","be","for",
    "with","that","this","their","they","as","on","at","if","it",
    "not","by","from","you","your","i","we","our","can","will",
    "when","which","any","all","ask","about","have","has","more",
    "such","also","both","what","how","use","may","each","than",
    "do","so","into","up","but","no","like","should","would","well",
    "them","these","those","then","after","before","whether","other",
    "its","been","has","had","were","was","am","he","she","his","her",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--json",    default="results/disease_acc.json")
    p.add_argument("--top_n",  type=int, default=10, help="top/bottom N instructions per disease")
    p.add_argument("--kw_n",   type=int, default=15, help="top N keywords per disease")
    p.add_argument("--out_dir", default="results")
    return p.parse_args()


def load_data(json_path):
    with open(json_path) as f:
        d = json.load(f)
    records = [r for r in d["records"] if r is not None]
    # inst_idx → {disease → acc}
    inst_disease = defaultdict(dict)
    inst_text    = {}
    inst_orig    = {}
    for r in records:
        idx = r["inst_idx"]
        inst_disease[idx][r["disease"]] = r["acc"]
        inst_text[idx]  = r["inst"]
        inst_orig[idx]  = r.get("orig_acc", None)
    return inst_disease, inst_text, inst_orig


# ── 분석 1: 질병별 top/bottom instruction ─────────────────────────────────
def analysis_top_bottom(inst_disease, inst_text, top_n=10):
    print("\n" + "=" * 70)
    print("=== [1] 질병별 TOP / BOTTOM instruction ===")
    print("=" * 70)

    for disease in DISEASES:
        ranked = sorted(
            [(idx, accs[disease]) for idx, accs in inst_disease.items() if disease in accs],
            key=lambda x: x[1], reverse=True
        )
        print(f"\n{'─'*70}")
        print(f"  {disease}")
        print(f"{'─'*70}")

        print(f"\n  ▶ TOP {top_n}  (acc 높은 순)")
        for rank, (idx, acc) in enumerate(ranked[:top_n], 1):
            snippet = inst_text[idx][:200].replace("\n", " ")
            print(f"    [{rank:2d}] acc={acc:.3f}  {snippet}...")

        print(f"\n  ▶ BOTTOM {top_n}  (acc 낮은 순)")
        for rank, (idx, acc) in enumerate(ranked[-top_n:][::-1], 1):
            snippet = inst_text[idx][:200].replace("\n", " ")
            print(f"    [{rank:2d}] acc={acc:.3f}  {snippet}...")


# ── 분석 2: Cross-disease 상관관계 히트맵 ────────────────────────────────
def analysis_correlation(inst_disease, out_dir):
    import numpy as np
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[SKIP] matplotlib 없음 — 상관관계 히트맵 생략")
        return

    print("\n" + "=" * 70)
    print("=== [2] Cross-disease 상관관계 ===")
    print("=" * 70)

    # instruction × disease 행렬 구성
    all_idx = sorted(inst_disease.keys())
    mat = np.full((len(all_idx), len(DISEASES)), np.nan)
    for i, idx in enumerate(all_idx):
        for j, d in enumerate(DISEASES):
            if d in inst_disease[idx]:
                mat[i, j] = inst_disease[idx][d]

    # 상관계수
    corr = np.full((len(DISEASES), len(DISEASES)), np.nan)
    for i in range(len(DISEASES)):
        for j in range(len(DISEASES)):
            mask = ~np.isnan(mat[:, i]) & ~np.isnan(mat[:, j])
            if mask.sum() > 2:
                c = np.corrcoef(mat[mask, i], mat[mask, j])[0, 1]
                corr[i, j] = c
                if i < j:
                    print(f"  {DISEASES[i]:<30} vs {DISEASES[j]:<30}  ρ={c:+.3f}")

    labels = [DISEASE_SHORT[d] for d in DISEASES]
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    plt.colorbar(im, ax=ax, label="Pearson r")
    ax.set_xticks(range(len(DISEASES)))
    ax.set_yticks(range(len(DISEASES)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    for i in range(len(DISEASES)):
        for j in range(len(DISEASES)):
            if not np.isnan(corr[i, j]):
                ax.text(j, i, f"{corr[i,j]:+.2f}", ha="center", va="center",
                        fontsize=9, color="white" if abs(corr[i,j]) > 0.5 else "black")
    ax.set_title("Cross-disease Instruction Accuracy Correlation")
    plt.tight_layout()
    path = f"{out_dir}/disease_corr.png"
    plt.savefig(path, dpi=150)
    print(f"\n  Saved → {path}")


# ── 분석 3: 질병별 high-acc instruction 키워드 빈도 ──────────────────────
def analysis_keywords(inst_disease, inst_text, kw_n=15, out_dir="results"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[SKIP] matplotlib 없음 — 키워드 플롯 생략")
        return

    print("\n" + "=" * 70)
    print("=== [3] 질병별 HIGH-acc instruction 키워드 ===")
    print("=" * 70)

    all_idx = sorted(inst_disease.keys())
    fig, axes = plt.subplots(1, len(DISEASES), figsize=(18, 5), sharey=False)

    for ax, disease in zip(axes, DISEASES):
        ranked = sorted(
            [(idx, inst_disease[idx].get(disease, 0)) for idx in all_idx],
            key=lambda x: x[1], reverse=True
        )
        top_half = [inst_text[idx] for idx, _ in ranked[:len(ranked)//2]]
        bot_half = [inst_text[idx] for idx, _ in ranked[len(ranked)//2:]]

        def word_freq(texts):
            words = re.findall(r"[a-z']+", " ".join(texts).lower())
            return Counter(w for w in words if w not in STOPWORDS and len(w) > 3)

        top_freq = word_freq(top_half)
        bot_freq = word_freq(bot_half)

        # high-acc에서 상대적으로 많이 나오는 단어
        total_top = sum(top_freq.values()) or 1
        total_bot = sum(bot_freq.values()) or 1
        scores = {}
        for w, cnt in top_freq.items():
            tf_top = cnt / total_top
            tf_bot = bot_freq.get(w, 0) / total_bot
            scores[w] = tf_top - tf_bot

        top_words = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:kw_n]

        print(f"\n  {disease}")
        for w, s in top_words:
            print(f"    {w:<25} +{s:.4f}")

        words  = [w for w, _ in top_words]
        values = [s for _, s in top_words]
        ax.barh(words[::-1], values[::-1], color="steelblue", alpha=0.8)
        ax.set_title(DISEASE_SHORT[disease], fontsize=10)
        ax.set_xlabel("TF diff (high - low acc)", fontsize=8)
        ax.axvline(0, color="black", linewidth=0.5)

    plt.suptitle("Keywords more frequent in HIGH-acc instructions (per disease)", fontsize=12)
    plt.tight_layout()
    path = f"{out_dir}/disease_keywords.png"
    plt.savefig(path, dpi=150)
    print(f"\n  Saved → {path}")


def main():
    args = parse_args()
    import os
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading {args.json} ...", flush=True)
    inst_disease, inst_text, inst_orig = load_data(args.json)
    print(f"  {len(inst_text)} unique instructions, {len(DISEASES)} diseases")

    analysis_top_bottom(inst_disease, inst_text, top_n=args.top_n)
    analysis_correlation(inst_disease, out_dir=args.out_dir)
    analysis_keywords(inst_disease, inst_text, kw_n=args.kw_n, out_dir=args.out_dir)

    print("\n완료.")


if __name__ == "__main__":
    main()
