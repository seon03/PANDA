"""
label_170_persona2.py

instruction_initial_label.pkl (15,850개 instruction)을
170개 patient pool에서 rollout마다 랜덤 샘플하여 라벨링.
--persona로 main.py의 PERSONA_KEYS와 동일한 번호(0~9)를 골라 어떤 persona로도 라벨링 가능
(기본값은 2 = impatient/low/normal, 하위호환).

각 instruction마다 n_rollouts=10 실행, per-rollout 환자/질병 정보 저장.

사전 준비: data/patient_profile_original.json, data/instruction_initial_label.pkl이
있어야 합니다 (README의 "데이터 준비" 절 참고 — patient_profile_original.json은 저장소에
포함돼 있지 않으므로 직접 준비해서 data/ 밑에 넣어야 합니다).

Usage (persona 2, 기존과 동일):
    python label_170_persona2.py \
        --vllm_ports 8000 8001 8002 \
        --workers 32 \
        --n_rollouts 10

Usage (다른 persona, 예: 6번):
    python label_170_persona2.py \
        --persona 6 \
        --vllm_ports 8000 8001 8002 \
        --workers 32 \
        --n_rollouts 10
    # --out을 안 주면 자동으로 data/label_170_persona6.json/.pkl 로 저장됨.
    # main.py는 저장된 이 이름을 persona 번호로 자동으로 찾아서 씁니다 (main.py의
    # _LABEL_PATH_BY_PERSONA 참고).

Smoke test:
    python label_170_persona2.py --max_inst 5 --vllm_ports 8000 --workers 4
"""

import argparse
import json
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

PATIENT_DB = "./data/patient_profile_original.json"

# main.py의 PERSONA_KEYS와 반드시 동일하게 유지할 것 — 여기서 라벨링한 pkl의 "persona" 값이
# main.py가 그 번호로 학습할 때 실제로 쓰는 persona와 어긋나면 안 되기 때문.
PERSONA_KEYS = {
    "0": {"cefr_type": "A", "personality_type": "distrust",    "recall_level_type": "high", "dazed_level_type": "normal"},
    "1": {"cefr_type": "A", "personality_type": "plain",       "recall_level_type": "high", "dazed_level_type": "normal"},
    "2": {"cefr_type": "A", "personality_type": "impatient",   "recall_level_type": "low",  "dazed_level_type": "normal"},
    "3": {"cefr_type": "A", "personality_type": "plain",       "recall_level_type": "high", "dazed_level_type": "high"},
    "4": {"cefr_type": "A", "personality_type": "verbose",     "recall_level_type": "high", "dazed_level_type": "normal"},
    "5": {"cefr_type": "A", "personality_type": "pleasing",    "recall_level_type": "high", "dazed_level_type": "normal"},
    "6": {"cefr_type": "A", "personality_type": "overanxious", "recall_level_type": "high", "dazed_level_type": "normal"},
    "7": {"cefr_type": "A", "personality_type": "verbose",     "recall_level_type": "high", "dazed_level_type": "normal"},
    "8": {"cefr_type": "C", "personality_type": "plain",       "recall_level_type": "high", "dazed_level_type": "normal"},
    "9": {"cefr_type": "A", "personality_type": "plain",       "recall_level_type": "low",  "dazed_level_type": "normal"},
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--persona",     default="2", choices=list(PERSONA_KEYS.keys()),
                   help="main.py의 PERSONA_KEYS 번호(0~9). 기본값 2")
    p.add_argument("--pkl",         default="./data/instruction_initial_label.pkl")
    p.add_argument("--patient_db",  default=PATIENT_DB)
    p.add_argument("--vllm_ports",  nargs="+", default=["8000"])
    p.add_argument("--n_rollouts",  type=int, default=10)
    p.add_argument("--workers",     type=int, default=32)
    p.add_argument("--out",         default=None,
                   help="기본값: data/label_170_persona<persona번호>.json")
    p.add_argument("--dialog_dir",  default=None,
                   help="대화 전문(JSONL) 저장 디렉토리. 기본값: <out 파일명>_dialogs/")
    p.add_argument("--max_inst",    type=int, default=None,
                   help="smoke test용: 앞 N개 instruction만 실행")
    p.add_argument("--save_every",  type=int, default=100,
                   help="N개 instruction 완료마다 checkpoint 저장")
    args = p.parse_args()
    if args.out is None:
        args.out = f"data/label_170_persona{args.persona}.json"
    return args


def load_instructions(pkl_path):
    with open(pkl_path, "rb") as f:
        d = pickle.load(f)
    instructions = d["instructions"]
    personas     = d.get("persona", [{}] * len(instructions))
    accuracies   = d.get("accuracy", [None] * len(instructions))
    return instructions, personas, accuracies


def load_cases(patient_db_path):
    with open(patient_db_path, encoding="utf-8") as f:
        cases = json.load(f)
    print(f"  → {len(cases)} patient cases loaded from {patient_db_path}", flush=True)
    return cases


def run_one(task):
    inst_idx, inst, port, all_cases, n_rollouts, dialog_dir, persona = task
    from run_rollout_reward import dialogue
    try:
        save_path = os.path.join(dialog_dir, f"inst_{inst_idx:05d}.jsonl")
        _, _, records = dialogue(
            inst,
            persona=persona,
            vllm_port=port,
            n_rollouts=n_rollouts,
            cases_override=all_cases,
            return_records=True,
            skip_patient_reward=True,
            save_path=save_path,
        )
        rollout_results = []
        n_correct = 0
        for rec in records:
            correct = 1 if rec.get("reward", {}).get("correct") == "Y" else 0
            n_correct += correct
            rollout_results.append({
                "hadm_id":        rec.get("case_id", "").split(":")[0],
                "gt_diagnosis":   rec.get("reward", {}).get("gt_diagnosis", ""),
                "pred_diagnosis": rec.get("reward", {}).get("pred_diagnosis", ""),
                "correct":        correct,
            })
        accuracy = n_correct / len(records) if records else 0.0
        return {
            "inst_idx":   inst_idx,
            "instruction": inst,
            "accuracy":   accuracy,
            "rollouts":   rollout_results,
        }
    except Exception as e:
        print(f"[ERROR] inst={inst_idx}: {e}", flush=True)
        return {
            "inst_idx":   inst_idx,
            "instruction": inst,
            "accuracy":   -1.0,
            "rollouts":   [],
        }


def save_ckpt(path, ckpt):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(ckpt, f)
    os.replace(tmp, path)


def main():
    args = parse_args()
    persona = PERSONA_KEYS[args.persona]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    ckpt_path = args.out.replace(".json", ".ckpt.json")

    dialog_dir = args.dialog_dir or args.out.replace(".json", "_dialogs")
    os.makedirs(dialog_dir, exist_ok=True)
    print(f"Persona {args.persona}: {persona}", flush=True)
    print(f"Dialog transcripts → {dialog_dir}/", flush=True)

    print(f"Loading instructions from {args.pkl} ...", flush=True)
    instructions, personas, accuracies = load_instructions(args.pkl)
    if args.max_inst:
        instructions = instructions[:args.max_inst]
        personas     = personas[:args.max_inst]
        accuracies   = accuracies[:args.max_inst]
    print(f"  → {len(instructions)} instructions", flush=True)

    print(f"Loading patient pool from {args.patient_db} ...", flush=True)
    all_cases = load_cases(args.patient_db)

    ports = args.vllm_ports
    tasks = [
        (i, instructions[i], ports[i % len(ports)], all_cases, args.n_rollouts, dialog_dir, persona)
        for i in range(len(instructions))
    ]
    total = len(tasks)
    print(f"\nTotal tasks: {total}  n_rollouts={args.n_rollouts}  workers={args.workers}  ports={ports}\n", flush=True)

    # 체크포인트 복원
    ckpt = {}
    if os.path.isfile(ckpt_path):
        with open(ckpt_path) as f:
            ckpt = json.load(f)
        print(f"[RESUME] {len(ckpt)}/{total} already done.", flush=True)

    results = list(ckpt.values())
    pending = [t for t in tasks if str(t[0]) not in ckpt]
    if len(pending) < total:
        print(f"[RESUME] Skipping {total - len(pending)}, running {len(pending)} remaining.", flush=True)

    t0   = time.time()
    done = total - len(pending)
    last_ckpt = done

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, t): t for t in pending}
        for fut in as_completed(futures):
            r = fut.result()
            done += 1
            results.append(r)
            ckpt[str(r["inst_idx"])] = r

            elapsed   = time.time() - t0
            processed = done - (total - len(pending))
            remaining = (len(pending) - processed) * elapsed / processed if processed > 0 else 0
            rm, rs    = divmod(int(remaining), 60)

            print(
                f"[{done}/{total}] inst={r['inst_idx']:>5}  acc={r['accuracy']:.3f}"
                f"  ~{rm}m{rs:02d}s left",
                flush=True,
            )

            if done - last_ckpt >= args.save_every:
                save_ckpt(ckpt_path, ckpt)
                print(f"[CKPT] Saved at {done}/{total}", flush=True)
                last_ckpt = done

    save_ckpt(ckpt_path, ckpt)

    # JSON 저장
    results_sorted = sorted(results, key=lambda r: r["inst_idx"])
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results_sorted, f, ensure_ascii=False, indent=2)
    print(f"\nSaved {len(results_sorted)} records → {args.out}", flush=True)

    # PKL 저장
    n_inst = len(instructions)
    accuracy_list      = [None] * n_inst
    per_rollout_labels = [None] * n_inst
    for r in results:
        idx = r["inst_idx"]
        if 0 <= idx < n_inst:
            accuracy_list[idx]      = r["accuracy"]
            per_rollout_labels[idx] = r["rollouts"]

    pkl_path = args.out.replace(".json", ".pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump({
            "instructions":      instructions,
            "persona":           persona,
            "accuracy":          accuracy_list,
            "per_rollout_labels": per_rollout_labels,
        }, f)
    print(f"Saved pkl → {pkl_path}", flush=True)

    # 요약
    valid_acc = [r["accuracy"] for r in results if r["accuracy"] >= 0]
    if valid_acc:
        print(f"\nOverall acc={sum(valid_acc)/len(valid_acc):.3f}  ({len(valid_acc)}/{total})")

    if os.path.isfile(ckpt_path):
        os.remove(ckpt_path)


if __name__ == "__main__":
    main()
