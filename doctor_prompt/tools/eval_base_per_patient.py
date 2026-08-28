"""
eval_base_per_patient.py

base doctor 프롬프트 (instruction 추가 없이) 로
170개 환자 케이스를 각각 1회 rollout하여 진단 정확도를 측정.

결과 저장:
  results/base_per_patient.json  — 환자별 상세 결과
  results/base_per_patient.png   — 질병별 정확도 bar chart

Usage:
    python eval_base_per_patient.py \
        --vllm_ports 8000 8001 \
        --workers 8 \
        --out results/base_per_patient.json

Smoke test:
    python eval_base_per_patient.py --vllm_ports 8000 --workers 2 --max_cases 5
"""

import argparse
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

# ── patient DB 경로 ───────────────────────────────────────────────────────────
PATIENT_DB = "/home/panda/PatientSim/src/data/final_data/patient_profile_original.json"

PERSONA_0 = {
    "cefr_type":         "A",
    "personality_type":  "distrust",
    "recall_level_type": "high",
    "dazed_level_type":  "normal",
}

DISEASES = [
    "Intestinal obstruction",
    "Pneumonia",
    "Urinary tract infection",
    "Myocardial infarction",
    "Cerebral infarction",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--vllm_ports", nargs="+", default=["8000", "8001"])
    p.add_argument("--workers",    type=int, default=8)
    p.add_argument("--out",        default="results/base_per_patient.json")
    p.add_argument("--max_cases",  type=int, default=None,
                   help="상위 N개 케이스만 테스트 (smoke test용)")
    return p.parse_args()


def load_cases(db_path, max_cases=None):
    with open(db_path, encoding="utf-8") as f:
        cases = json.load(f)
    if max_cases:
        cases = cases[:max_cases]
    return cases


def run_one_case(task):
    """단일 환자 케이스에 대해 1회 rollout."""
    case_idx, case, port = task
    from run_rollout_reward import dialogue

    hadm_id   = case.get("hadm_id", case_idx)
    diagnosis = case.get("diagnosis", "unknown")

    try:
        acc, pat, records = dialogue(
            "",                     # instruction 없는 베이스
            PERSONA_0,
            vllm_port=port,
            n_rollouts=1,
            cases_override=[case],
            return_records=True,
            skip_patient_reward=True,
        )
        rec = records[0] if records else {}
        reward = rec.get("reward", {})
        return {
            "case_idx":       case_idx,
            "hadm_id":        hadm_id,
            "age":            case.get("age"),
            "gender":         case.get("gender"),
            "race":           case.get("race"),
            "diagnosis":      diagnosis,
            "correct":        reward.get("correct", "N"),
            "pred_diagnosis": reward.get("pred_diagnosis", ""),
            "gt_diagnosis":   reward.get("gt_diagnosis", diagnosis),
        }
    except Exception as e:
        print(f"[ERROR] case_idx={case_idx} hadm_id={hadm_id}: {e}", flush=True)
        return {
            "case_idx":       case_idx,
            "hadm_id":        hadm_id,
            "age":            case.get("age"),
            "gender":         case.get("gender"),
            "race":           case.get("race"),
            "diagnosis":      diagnosis,
            "correct":        "ERROR",
            "pred_diagnosis": "",
            "gt_diagnosis":   diagnosis,
        }


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    print(f"Loading cases from {PATIENT_DB} ...", flush=True)
    cases = load_cases(PATIENT_DB, args.max_cases)
    print(f"  → {len(cases)} cases", flush=True)

    ports = args.vllm_ports
    tasks = [(i, case, ports[i % len(ports)]) for i, case in enumerate(cases)]

    total   = len(tasks)
    results = []
    t0      = time.time()
    done    = 0

    print(f"\nRunning {total} cases with workers={args.workers}, ports={ports}\n", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one_case, t): t for t in tasks}
        for fut in as_completed(futures):
            r = fut.result()
            done += 1
            elapsed   = time.time() - t0
            remaining = (total - done) * elapsed / done if done else 0
            rm, rs    = divmod(int(remaining), 60)
            results.append(r)
            print(
                f"[{done:>3}/{total}] hadm={r['hadm_id']}  disease={r['diagnosis']:<30}"
                f"  correct={r['correct']}  pred={r['pred_diagnosis'][:40]!r}"
                f"  ~{rm}m{rs:02d}s left",
                flush=True,
            )

    # ── 집계 ──────────────────────────────────────────────────────────────
    disease_results = defaultdict(list)
    for r in results:
        if r["correct"] != "ERROR":
            disease_results[r["diagnosis"]].append(r["correct"] == "Y")

    print("\n" + "=" * 65)
    print("=== BASE ACCURACY PER DISEASE (no instruction) ===")
    print("=" * 65)
    summary = {}
    for disease in DISEASES:
        bools = disease_results[disease]
        if not bools:
            print(f"  {disease:<35} — no data")
            continue
        acc = sum(bools) / len(bools)
        print(f"  {disease:<35}  acc={acc:.3f}  ({sum(bools)}/{len(bools)})")
        summary[disease] = {"acc": acc, "n_correct": sum(bools), "n_total": len(bools)}

    all_bools = [r["correct"] == "Y" for r in results if r["correct"] != "ERROR"]
    overall   = sum(all_bools) / len(all_bools) if all_bools else 0.0
    print(f"\n  Overall: acc={overall:.3f}  ({sum(all_bools)}/{len(all_bools)})")
    print("=" * 65)

    # ── 저장 ──────────────────────────────────────────────────────────────
    output = {
        "summary_by_disease": summary,
        "overall_acc":        overall,
        "n_cases":            len(results),
        "persona":            PERSONA_0,
        "records":            results,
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

        labels = [d for d in DISEASES if d in summary]
        accs   = [summary[d]["acc"] for d in labels]
        ns     = [summary[d]["n_total"] for d in labels]

        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(labels))
        bars = ax.bar(x, accs, color="steelblue", alpha=0.8)
        ax.axhline(overall, color="red", linestyle="--", label=f"overall={overall:.3f}")
        ax.set_xticks(x)
        ax.set_xticklabels([l.replace(" ", "\n") for l in labels], fontsize=10)
        ax.set_ylabel("Accuracy (1 rollout per patient)")
        ax.set_ylim(0, 1)
        ax.set_title("Base Doctor Prompt Accuracy per Disease (No Instruction)")
        for bar, n in zip(bars, ns):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"n={n}", ha="center", va="bottom", fontsize=9)
        ax.legend()
        plt.tight_layout()

        plot_path = args.out.replace(".json", ".png")
        plt.savefig(plot_path, dpi=150)
        print(f"Plot saved → {plot_path}", flush=True)
    except Exception as e:
        print(f"Plot skipped: {e}", flush=True)


if __name__ == "__main__":
    main()
