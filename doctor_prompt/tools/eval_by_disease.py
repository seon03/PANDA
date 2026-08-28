"""
eval_by_disease.py

instruction_persona_0_7.pkl에서 N개 instruction을 랜덤 추출하여
5개 질병 각각에 대해 k명의 환자로 accuracy를 측정하고 질병별 비교.

Usage:
    python eval_by_disease.py \
        --pkl instruction_persona_0_7.pkl \
        --n_inst 50 \
        --n_patients 5 \
        --vllm_ports 8000 8001 \
        --workers 8 \
        --seed 42 \
        --out results/disease_acc.json

Smoke test:
    python eval_by_disease.py --n_inst 5 --n_patients 2 --vllm_ports 8000
"""

import argparse
import json
import os
import pickle
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

DISEASES = [
    "Intestinal obstruction",
    "Pneumonia",
    "Urinary tract infection",
    "Myocardial infarction",
    "Cerebral infarction",
]

PERSONA_0 = {
    "cefr_type": "A",
    "personality_type": "distrust",
    "recall_level_type": "high",
    "dazed_level_type": "normal",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pkl",        default="instruction_persona_0_7.pkl")
    p.add_argument("--n_inst",     type=int, default=50)
    p.add_argument("--n_patients", type=int, default=5,
                   help="rollouts per (instruction, disease) — each uses a different patient seed")
    p.add_argument("--vllm_ports", nargs="+", default=["8000", "8001"])
    p.add_argument("--workers",    type=int, default=8)
    p.add_argument("--seed",       type=int, default=42)
    p.add_argument("--out",        default="results/disease_acc.json")
    return p.parse_args()


def load_instructions(pkl_path, n, seed):
    with open(pkl_path, "rb") as f:
        d = pickle.load(f)
    insts   = d["instruction"]
    rewards = d["reward"]
    rng = random.Random(seed)
    indices = rng.sample(range(len(insts)), min(n, len(insts)))
    return [(insts[i], rewards[i]) for i in indices]


def run_one(task):
    """단일 (instruction, disease, port) 평가."""
    idx, inst, orig_acc, disease, port, n_patients = task
    from run_rollout_reward import dialogue
    try:
        acc, pat = dialogue(
            inst,
            PERSONA_0,
            vllm_port=port,
            n_rollouts=n_patients,
            disease_filter=disease,
        )
        return {
            "inst_idx":  idx,
            "disease":   disease,
            "acc":       acc,
            "pat":       pat,
            "orig_acc":  orig_acc,
            "inst":      inst,
        }
    except Exception as e:
        print(f"[ERROR] inst={idx} disease={disease}: {e}", flush=True)
        return None


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    print(f"Loading {args.n_inst} instructions from {args.pkl} ...", flush=True)
    inst_list = load_instructions(args.pkl, args.n_inst, args.seed)
    print(f"  → {len(inst_list)} instructions loaded", flush=True)

    # 태스크 생성: instruction × disease
    tasks = []
    ports = args.vllm_ports
    for idx, (inst, orig_acc) in enumerate(inst_list):
        for disease in DISEASES:
            port = ports[idx % len(ports)]
            tasks.append((idx, inst, orig_acc, disease, port, args.n_patients))

    total = len(tasks)
    print(f"\nTotal tasks: {total}  ({len(inst_list)} inst × {len(DISEASES)} diseases × {args.n_patients} patients)", flush=True)
    print(f"Running with workers={args.workers}, ports={ports}\n", flush=True)

    results = []
    t0 = time.time()
    done = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, t): t for t in tasks}
        for fut in as_completed(futures):
            r = fut.result()
            done += 1
            elapsed = time.time() - t0
            remaining = (total - done) * elapsed / done
            rm, rs = divmod(int(remaining), 60)
            if r is not None:
                results.append(r)
                print(
                    f"[{done}/{total}] inst={r['inst_idx']}  disease={r['disease']:<30}"
                    f"  acc={r['acc']:.3f}  ~{rm}m{rs:02d}s left",
                    flush=True,
                )
            else:
                print(f"[{done}/{total}] FAILED  ~{rm}m{rs:02d}s left", flush=True)

    # ── 집계 ──────────────────────────────────────────────────────────────
    disease_accs = defaultdict(list)
    for r in results:
        disease_accs[r["disease"]].append(r["acc"])

    print("\n" + "=" * 60)
    print("=== ACCURACY BY DISEASE ===")
    print("=" * 60)
    summary = {}
    for disease in DISEASES:
        accs = disease_accs[disease]
        if not accs:
            print(f"  {disease:<35} — no data")
            continue
        mean = sum(accs) / len(accs)
        std  = (sum((x - mean) ** 2 for x in accs) / len(accs)) ** 0.5
        best  = max(accs)
        worst = min(accs)
        print(f"  {disease:<35}  mean={mean:.3f}  std={std:.3f}  best={best:.3f}  worst={worst:.3f}  n={len(accs)}")
        summary[disease] = {"mean": mean, "std": std, "best": best, "worst": worst, "n": len(accs), "accs": accs}

    overall = [r["acc"] for r in results]
    print(f"\n  Overall mean: {sum(overall)/len(overall):.3f}  (n={len(overall)})")
    print("=" * 60)

    # ── 저장 ──────────────────────────────────────────────────────────────
    output = {
        "args": vars(args),
        "summary_by_disease": summary,
        "records": results,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\nSaved → {args.out}", flush=True)

    # ── 플롯 ──────────────────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        fig, ax = plt.subplots(figsize=(10, 5))
        labels = [d for d in DISEASES if d in summary]
        means  = [summary[d]["mean"] for d in labels]
        stds   = [summary[d]["std"]  for d in labels]
        x = np.arange(len(labels))

        ax.bar(x, means, yerr=stds, capsize=5, color="steelblue", alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([l.replace(" ", "\n") for l in labels], fontsize=10)
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1)
        ax.set_title(f"Accuracy by Disease  (n_inst={args.n_inst}, n_patients={args.n_patients})")
        ax.axhline(sum(means) / len(means), color="red", linestyle="--", label="overall mean")
        ax.legend()
        plt.tight_layout()

        plot_path = args.out.replace(".json", ".png")
        plt.savefig(plot_path, dpi=150)
        print(f"Plot saved → {plot_path}", flush=True)
    except Exception as e:
        print(f"Plot skipped: {e}", flush=True)


if __name__ == "__main__":
    main()
