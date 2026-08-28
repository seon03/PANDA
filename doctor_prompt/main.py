import sys
import os
import shutil
import gc
from hf_paths import setup_hf_cache

setup_hf_cache()

import random
import pickle
import yaml
import glob
import json
import torch
import pandas as pd
import math
import numpy as np
import wandb
from random import randint
from datasets import load_dataset
from transformers import pipeline, set_seed, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trlx import trlx
from trlx.data.default_configs import TRLConfig, default_ilql_config, default_ppo_config
from huggingface_hub import HfApi
from typing import Dict, List
import pathlib
from doctor_function import *
from run_rollout_reward import dialogue

PATIENTS_5_PATH = "./data/patient_profile_original.json"   # 실제로는 170명 전체 (5명 고정 아님, README 참고)

PERSONAS = {
    "doc_personality": [
        "plain",
        "Kind and Patient",
        "Efficient Triage",
        "Highly Analytical",
        "Direct and Blunt",
        "Cynical",
        "Angry or Irritable",
        "Low-Empathy",
        "Compassionate but Firm",
        "Culturally and Linguistically Adaptive",
        "High-Pressure Resuscitation",
    ],
    "personality": ["plain", "verbose", "pleasing", "impatient", "distrust", "overanxious"],
    "cefr": ["A", "B", "C"],
    "memory_recall_level": ["low", "high"],
    "dazed_level": ["normal", "high"],
}

PERSONA_KEYS = {
    "0": {"cefr_type": "A", "personality_type":  "distrust", "recall_level_type": "high",  "dazed_level_type":  "normal" },
    "1": {"cefr_type": "A", "personality_type":  "plain", "recall_level_type": "high",  "dazed_level_type":  "normal" },
    "2": {"cefr_type": "A", "personality_type":  "impatient", "recall_level_type": "low",  "dazed_level_type":  "normal" },
    "3": {"cefr_type": "A", "personality_type":  "plain", "recall_level_type": "high",  "dazed_level_type":  "high" },
    "4": {"cefr_type": "A", "personality_type":  "verbose", "recall_level_type": "high",  "dazed_level_type":  "normal" },
    "5": {"cefr_type": "A", "personality_type":  "pleasing", "recall_level_type": "high",  "dazed_level_type":  "normal" },
    "6": {"cefr_type": "A", "personality_type":  "overanxious", "recall_level_type": "high",  "dazed_level_type":  "normal" },
    "7": {"cefr_type": "A", "personality_type":  "verbose", "recall_level_type": "high",  "dazed_level_type":  "normal" },
    "8": {"cefr_type": "C", "personality_type":  "plain", "recall_level_type": "high",  "dazed_level_type":  "normal" },
    "9": {"cefr_type": "A", "personality_type":  "plain", "recall_level_type": "low",  "dazed_level_type":  "normal" }
 }

# Command-line arguments  (defaults: persona=0, GPU=0)
# --label-only can appear anywhere in argv
label_only = "--label-only" in sys.argv
_pos_args   = [a for a in sys.argv[1:] if not a.startswith("--")]
arg1        = _pos_args[0] if len(_pos_args) > 0 else "0"
arg2        = _pos_args[1] if len(_pos_args) > 1 else None
# GPU selection: prefer CUDA_VISIBLE_DEVICES from environment (set before import),
# fall back to arg2 if explicitly given.
if arg2 is not None and "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = arg2
persona = PERSONA_KEYS[arg1]


# Set device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device set to: {device}")

# Define model to be used as Prompt Generator
model_name = "meta-llama/Llama-3.1-8B-Instruct"
# Llama-3.1-8B-Instruct
# Qwen2.5-7B-Instruct

if label_only:
    model     = None
    tokenizer = None


def label_instructions(instructions, personas, workers=None, vllm_ports=None, n_rollouts=20):
    """Parallel dialogue() labeling with the SAME reward semantics as epoch 0.

    Returns (accuracy_list, patient_reward_list) aligned 1:1 with `instructions`.
    `accuracy` is what is used as the RL reward, exactly like epoch 0
    (epoch 0 does `rewards = accuracy_list`).

    vllm_ports: list of port strings to round-robin across (e.g. ["8000","8001"]).
                If None, dialogue() auto-discovers a reachable port.
    n_rollouts: number of rollouts per instruction passed to dialogue().
    """
    import time as _time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    n = len(instructions)
    accuracy_list       = [None] * n
    patient_reward_list = [None] * n
    workers = workers or int(os.environ.get("LABEL_WORKERS", "8"))
    _ports = list(vllm_ports) if vllm_ports else None

    def _label_one(args):
        idx, inst, p = args
        effective_persona = p if p else None
        kwargs = {"n_rollouts": n_rollouts}
        if _ports:
            kwargs["vllm_port"] = _ports[idx % len(_ports)]
        acc, pat_reward = dialogue(inst, effective_persona, **kwargs)
        return idx, acc, pat_reward

    t0   = _time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_label_one, (i, inst, p))
            for i, (inst, p) in enumerate(zip(instructions, personas))
        ]
        for fut in as_completed(futures):
            idx, acc, pat_reward = fut.result()
            accuracy_list[idx]       = acc
            patient_reward_list[idx] = pat_reward
            done += 1
            elapsed   = _time.time() - t0
            remaining = (n - done) * elapsed / done
            rm, rs    = divmod(int(remaining), 60)
            print(
                f"[LABEL] {done}/{n}  idx={idx}"
                f"  acc={acc:.3f}  pat={pat_reward:.3f}"
                f"  ~{rm}m {rs:02d}s remaining",
                flush=True,
            )

    return accuracy_list, patient_reward_list


def label_instructions_5patients(instructions, personas, patients_5, vllm_ports, workers=8,
                                  ckpt_path=None, save_every=100, sample_size=None):
    """각 instruction을 patients_5 풀 중 sample_size명(랜덤, instruction별 고정 시드)에 대해 평가.
    sample_size가 None이거나 len(patients_5) 이상이면 전원 평가(기존 동작).

    Returns:
        accuracy_list   : List[float]            — 평가된 환자들 평균 acc (RL reward로 사용)
        per_patient_acc : List[Dict[int, float]] — [n_inst] 각 instruction에서 실제 평가된
                          {patient_idx: acc} (instruction마다 평가 대상이 다를 수 있어 dict)

    ckpt_path: 중간 저장 경로. 지정 시 save_every 태스크마다 저장하고,
               파일이 이미 있으면 이어서 진행.
    """
    import time as _time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    n, n_pat = len(instructions), len(patients_5)
    if sample_size is None or sample_size >= n_pat:
        patient_idx_by_inst = [list(range(n_pat)) for _ in range(n)]
    else:
        # instruction별 고정 시드 → 같은 instruction 리스트로 재실행/재개 시 항상 동일한
        # 환자 조합을 뽑아서, 체크포인트에 이미 있는 (i, j) 결과를 최대한 재사용한다.
        patient_idx_by_inst = [
            sorted(random.Random(i).sample(range(n_pat), sample_size)) for i in range(n)
        ]
    total = sum(len(js) for js in patient_idx_by_inst)
    all_tasks = [
        (i, j, instructions[i], personas[i],
         patients_5[j], vllm_ports[(i * n_pat + j) % len(vllm_ports)])
        for i, js in enumerate(patient_idx_by_inst) for j in js
    ]
    raw: dict = {}

    # Resume from checkpoint if exists
    if ckpt_path and os.path.isfile(ckpt_path):
        with open(ckpt_path, "rb") as _f:
            raw = pickle.load(_f).get("raw", {})
        print(f"[LABEL5] Resumed from {ckpt_path}: {len(raw)}/{total} tasks already done",
              flush=True)

    # Skip already-completed tasks
    tasks = [(i, j, inst, p, pat, port)
             for (i, j, inst, p, pat, port) in all_tasks
             if (i, j) not in raw]

    _FALLBACK_PERSONA = {
        "cefr_type": "B",
        "personality_type": "plain",
        "recall_level_type": "high",
        "dazed_level_type": "normal",
    }

    def _run_one(task):
        i, j, inst, p, patient, port = task
        if not p or not any(p.get(k) for k in ("cefr_type", "cefr",
                                                 "personality_type", "personality")):
            p = _FALLBACK_PERSONA
        acc, _, _ = dialogue(
            inst, p,
            vllm_port=port,
            n_rollouts=1,
            cases_override=[patient],
            return_records=True,
            skip_patient_reward=True,
        )
        return i, j, acc

    t0, done_new = _time.time(), 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_run_one, t): t for t in tasks}
        for fut in as_completed(futures):
            i, j, acc = fut.result()
            raw[(i, j)] = acc
            done_new  += 1
            done_total = len(raw)
            elapsed    = _time.time() - t0
            remaining  = (total - done_total) * elapsed / done_new if done_new else 0
            rm, rs     = divmod(int(remaining), 60)
            diag = patients_5[j].get("diagnosis", f"p{j}")[:20]
            print(f"[LABEL5] {done_total}/{total}  inst={i} [{diag}]  acc={acc:.0f}"
                  f"  ~{rm}m{rs:02d}s left", flush=True)

            if ckpt_path and done_new % save_every == 0:
                with open(ckpt_path, "wb") as _f:
                    pickle.dump({"raw": raw}, _f)
                print(f"[LABEL5] Checkpoint saved ({done_total}/{total}) → {ckpt_path}",
                      flush=True)

    # 완료 후 ckpt 삭제
    if ckpt_path and os.path.isfile(ckpt_path):
        os.remove(ckpt_path)
        print(f"[LABEL5] Checkpoint removed (labeling complete)", flush=True)

    accuracy_list   = []
    per_patient_acc = []
    for i, js in enumerate(patient_idx_by_inst):
        pat_dict = {j: raw.get((i, j), 0.0) for j in js}
        accuracy_list.append(float(np.mean(list(pat_dict.values()))) if pat_dict else 0.0)
        per_patient_acc.append(pat_dict)
    return accuracy_list, per_patient_acc


def _per_diagnosis_acc(patients_5, pp_list):
    """Average per-patient accuracy grouped by diagnosis.

    patients_5 has multiple patients per diagnosis (e.g. 34 MI patients);
    this sums/counts across all of them per diagnosis instead of keeping only
    one patient's value.
    """
    from collections import defaultdict
    sums = defaultdict(float)
    counts = defaultdict(int)
    for j, pat in enumerate(patients_5):
        diag = pat.get("diagnosis", f"patient_{j}")
        for pp in pp_list:
            if j in pp:
                sums[diag] += pp[j]
                counts[diag] += 1
    return {diag: (sums[diag] / counts[diag] if counts[diag] else float("nan"))
            for diag in sums}


def _save_with_heads(model, directory):
    """Save base LLM (HuggingFace format) + ILQL Q/V head weights separately.

    HuggingFace save_pretrained only persists base model keys; ILQL heads
    (q_heads, target_q_heads, v_head) are saved alongside as pytorch_model.bin.
    The existing TRLX patch in modeling_base.py loads pytorch_model.bin with
    strict=False on the next trlx.train() call, so only head keys are applied.

    Only rank 0 writes to disk; other ranks skip.
    """
    rank = int(os.environ.get("RANK", "0"))
    if rank != 0:
        return

    # Unwrap DistributedDataParallel if present
    unwrapped = model.module if hasattr(model, "module") else model

    # Remove existing directory to avoid permission conflicts from previous runs
    import shutil
    if os.path.exists(directory):
        shutil.rmtree(directory)
    os.makedirs(directory, exist_ok=True)
    base = getattr(unwrapped, "base_model", unwrapped)
    if hasattr(base, "merge_and_unload"):
        # peft-wrapped (LoRA): merge adapter into the base weights before saving,
        # so the checkpoint on disk stays a normal standalone HF model — every
        # downstream reload (AutoModelForCausalLM.from_pretrained, next epoch's
        # model_path, vLLM serving) keeps working unchanged.
        base = base.merge_and_unload()
    base.save_pretrained(directory)
    head_state = {}
    for head_name in ("q_heads", "target_q_heads", "v_head"):
        head_module = getattr(unwrapped, head_name, None)
        if head_module is not None:
            for k, v in head_module.state_dict().items():
                head_state[f"{head_name}.{k}"] = v
    if head_state:
        torch.save(head_state, os.path.join(directory, "pytorch_model.bin"))
    print(f"[SAVE] Checkpoint with ILQL heads → {directory}", flush=True)


def main():
    # Model and configuration setup
    default_config = default_ilql_config().to_dict()
    # Update configuration for training
    default_config['train']['tracker'] = 'wandb'
    default_config['train']['save_best'] = False
    default_config['train']['save_optimizer'] = False
    default_config['train']['checkpoint_dir'] = './ckpts_trlx'
    default_config['train']['seq_length'] = 256
    default_config['train']['batch_size'] = 8
    # default_config['method']['gen_kwargs']['max_new_tokens'] = 1024
    default_config['model']['model_path'] = model_name
    default_config['tokenizer']['tokenizer_path'] = model_name
    default_config['tokenizer']['padding_side'] = 'left'

    # Reverted to match main_v2.py exactly (the run that actually improved
    # 0.587→0.6725, for persona 0): dense num_layers_unfrozen=2, no LoRA.
    # We'd switched to LoRA assuming "only 2 layers" was the capacity
    # bottleneck, but main_v2 hit 0.6725 with this exact dense/2-layer setup —
    # capacity was never the issue. Full fine-tune (num_layers_unfrozen=-1) is
    # what OOM'd/diverged earlier; plain 2-layer dense never had that problem.
    default_config['model']['num_layers_unfrozen'] = 2
    default_config['optimizer']['kwargs']['lr'] = 1e-5
    default_config['scheduler']['kwargs']['T_max'] = 20000
    default_config['scheduler']['kwargs']['eta_min'] = 1e-6
    default_config['method']['steps_for_target_q_sync'] = 100
    # cql_scale HIGHER (more pessimistic, prevents Q divergence), tau LOWER
    # (removes V's optimistic bias), gamma LOWER (shortens the bootstrapping
    # chain) — main_v2's values, kept from the LoRA experiment since they were
    # a real, separately-verified improvement over our original 0.01/default.
    default_config['method']['cql_scale'] = 1.0
    default_config['method']['tau'] = 0.5
    default_config['method']['gamma'] = 0.95

    # ── Smoke test: 권한·디렉토리 쓰기 사전 확인 ────────────────────────
    smoke_test = "--smoke-test" in sys.argv
    if smoke_test:
        print("[SMOKE] Checking write permissions for checkpoint directories ...", flush=True)
        for _dir in ["./temp_inner_ckpt_smoke", "./ckpts_trlx", "./results"]:
            try:
                os.makedirs(_dir, exist_ok=True)
                _probe = os.path.join(_dir, "_smoke_probe.txt")
                with open(_probe, "w") as f:
                    f.write("ok")
                os.remove(_probe)
                print(f"  [OK] {_dir}", flush=True)
            except Exception as e:
                print(f"  [FAIL] {_dir}: {e}", flush=True)
        if os.path.exists("./temp_inner_ckpt_smoke"):
            shutil.rmtree("./temp_inner_ckpt_smoke")
        print("[SMOKE] Permission check complete. Exiting.", flush=True)
        return

    # ── 5명 고정 환자 로드 ────────────────────────────────────────────────
    with open(PATIENTS_5_PATH, encoding="utf-8") as _f:
        patients_5 = json.load(_f)
    print(f"[MAIN] Loaded {len(patients_5)} fixed patients from {PATIENTS_5_PATH}:", flush=True)
    for _p in patients_5:
        print(f"  hadm_id={_p.get('hadm_id')}  diagnosis={_p.get('diagnosis')}", flush=True)

    # Tokenizer (for data preprocessing only; TRLX loads its own copy)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, model_max_length=256)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Fixed eval set for per-epoch accuracy tracking (sampled once, reused every epoch)
    EVAL_N = 50
    _eval_set = None  # populated after label file is loaded

    RUN_TAG    = "0812"
    TEMP_CKPT  = f"./temp_inner_ckpt_panda_{arg1}_{RUN_TAG}"
    EVAL_PORTS = ["8000", "8001", "8002"]   # vLLM on GPU 4, 5, 6
    epoch_acc_log = []   # {epoch, mean_acc, per_patient} — for plotting

    _epoch_acc_json_path = f"./results/epoch_acc_persona{arg1}_{RUN_TAG}.json"

    def _save_epoch_acc_log():
        # 중간에 죽어도 그때까지 완료된 epoch 결과는 남도록, 매 epoch마다 호출됨
        # JSON 저장과 플롯 저장을 분리: 플롯이 실패해도 JSON(결과 원본)은 항상 남는다.
        if not epoch_acc_log:
            return
        os.makedirs("./results", exist_ok=True)

        try:
            import json as _json
            with open(_epoch_acc_json_path, "w", encoding="utf-8") as _f:
                _json.dump(epoch_acc_log, _f, ensure_ascii=False, indent=2)
            print(f"[PLOT] Data → {_epoch_acc_json_path}", flush=True)
        except Exception as e:
            print(f"[PLOT] JSON 저장 실패: {e}", flush=True)

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            epochs_x = [e["epoch"] for e in epoch_acc_log]
            means_y  = [e["mean_acc"] for e in epoch_acc_log]

            fig, ax = plt.subplots(figsize=(9, 5))
            ax.plot(epochs_x, means_y, "o-", linewidth=2, label="mean acc", color="steelblue")

            if epoch_acc_log[0].get("per_patient"):
                colors = ["coral", "green", "purple", "orange", "brown"]
                for ci, diag in enumerate(epoch_acc_log[0]["per_patient"]):
                    diag_accs = [e["per_patient"].get(diag, 0) for e in epoch_acc_log]
                    ax.plot(epochs_x, diag_accs, "--o", alpha=0.75,
                            color=colors[ci % len(colors)], label=diag[:20])

            ax.set_xlabel("Epoch")
            ax.set_ylabel("Accuracy")
            ax.set_title(f"Accuracy per Epoch — Persona {arg1} (5-patient eval)")
            ax.set_ylim(0, 1.05)
            ax.set_xticks(epochs_x)
            ax.legend(fontsize=8, loc="lower right")
            plt.tight_layout()

            plot_path = f"./results/epoch_acc_persona{arg1}_{RUN_TAG}.png"
            plt.savefig(plot_path, dpi=150)
            plt.close(fig)
            print(f"[PLOT] Saved → {plot_path}", flush=True)
        except Exception as e:
            print(f"[PLOT] Skipped: {e}", flush=True)

    # 이미 완료된 epoch 결과가 있으면 로드 — 재시작 시 완료된 epoch는 통째로 스킵
    _completed_epochs = {}
    if os.path.isfile(_epoch_acc_json_path):
        try:
            import json as _json
            with open(_epoch_acc_json_path, "r", encoding="utf-8") as _f:
                for _e in _json.load(_f):
                    _completed_epochs[_e["epoch"]] = _e
            print(f"[RESUME] 완료된 epoch 로드됨: {sorted(_completed_epochs)}", flush=True)
        except Exception as e:
            print(f"[RESUME] epoch_acc_log 로드 실패: {e}", flush=True)

    # persona별 초기 라벨링 파일 매핑. label_170_persona2.py --persona <N> 으로
    # 라벨링하면 관례상 ./data/label_170_persona<N>.pkl 에 저장되므로, 명시적으로
    # 다른 경로에 있는 것만 여기 예외로 적어두면 된다. (epoch 0 최초 실행과, 아래
    # resume 시 data/rewards/personas 재구성 양쪽에서 공통으로 씀 — 하드코딩된 채
    # 서로 다른 persona 파일을 가리키던 예전 버그를 막기 위해 한 곳에서만 계산한다.)
    _LABEL_PATH_BY_PERSONA = {
        "0": "./data/label_per_patient_reward.pkl",  # 5명 고정 환자로 라벨링된 옛 파일 (README 참고)
    }
    label_path = _LABEL_PATH_BY_PERSONA.get(
        arg1, f"./data/label_170_persona{arg1}.pkl"
    )

    # epoch 0이 이미 완료된 상태로 재시작하면 아래 for문의 [epoch in _completed_epochs]
    # 분기가 epoch==0의 데이터 로딩 블록(→ data/rewards/personas 최초 생성)을 거치지
    # 않고 바로 continue하므로, epoch 1+에서 쓸 누적 data/rewards/personas를 여기서
    # 미리 재구성해둔다 (완료된 epoch들의 기여분을 순서대로 이어붙임).
    data, rewards, personas = [], [], []
    if _completed_epochs:
        if 0 in _completed_epochs:
            with open(label_path, "rb") as _f:
                _e0_data = pickle.load(_f)
            data    = list(_e0_data["instructions"])
            rewards = list(_e0_data["accuracy"])
            _e0_personas = _e0_data["persona"]
            personas = (list(_e0_personas) if isinstance(_e0_personas, list)
                        else [_e0_personas] * len(data))
        for _ep in sorted(e for e in _completed_epochs if e >= 1):
            with open(f"instruction_persona_panda_{arg1}_{_ep}_{RUN_TAG}.pkl", "rb") as _f:
                _prev = pickle.load(_f)
            data     += list(_prev["instruction"])
            rewards  += list(_prev["reward"])
            personas += [_prev["persona"]] * len(_prev["instruction"])
        print(f"[RESUME] data/rewards/personas 재구성: {len(data)}개"
              f" (완료된 epoch {sorted(_completed_epochs)} 기준)", flush=True)

    best_reward = 0
    for epoch in range(6):   # epoch 0=초벌구이, epoch 1-5=generate+eval+train
        print(f"Start to train Epoch: {epoch + 1}")

        if epoch in _completed_epochs:
            _cached = _completed_epochs[epoch]
            print(f"[SKIP] Epoch {epoch + 1} 이미 완료됨 (mean_acc={_cached['mean_acc']:.4f}). "
                  f"건너뜁니다.", flush=True)
            epoch_acc_log.append(_cached)
            best_reward = max(best_reward, _cached['mean_acc'])
            model_doctor = TEMP_CKPT
            default_config['model']['model_path'] = TEMP_CKPT
            continue

        # First epoch: Offline RL without letting RL-agent know the patient's persona
        if epoch == 0:
            result_all = {}
            # Load dataset and calculate rewards
            with open("./data/instruction_initial.pkl", "rb") as file:
                inst_file = pickle.load(file)

            instructions = inst_file["instructions"]
            personas     = inst_file["persona"]

            import time as _time
            from concurrent.futures import ThreadPoolExecutor, as_completed

            _total = len(instructions)
            os.makedirs("./results", exist_ok=True)
            # label_path는 위(resume 재구성 블록 이전)에서 이미 계산해둠
            ckpt_path   = "./results/instruction_initial_label_0.pkl.ckpt"
            LABEL_WORKERS  = int(os.environ.get("LABEL_WORKERS", "8"))
            SAVE_EVERY     = int(os.environ.get("SAVE_EVERY", "100"))

            # Skip labeling if already done
            if os.path.isfile(label_path):
                print(f"[MAIN] Found existing labels at {label_path}, skipping labeling.", flush=True)
                with open(label_path, "rb") as f:
                    _existing = pickle.load(f)
                instructions        = _existing["instructions"]
                personas            = _existing["persona"]
                if isinstance(personas, dict):
                    # label_170_persona2.py stores a single shared persona dict,
                    # but downstream code indexes personas[i] per instruction.
                    personas = [personas] * len(instructions)
                accuracy_list       = _existing["accuracy"]
                _pp_acc_list        = _existing.get("per_patient_acc", [])
            else:
                # Epoch 0 labeling: same 5-patient system as epoch 1+
                # (faster and consistent: 1 rollout per patient × 5 patients per instruction)
                print(f"[MAIN] Epoch 0 labeling: {_total} instructions × 5 patients "
                      f"(workers={LABEL_WORKERS}) ...", flush=True)
                accuracy_list, _pp_acc_list = label_instructions_5patients(
                    instructions, personas, patients_5, EVAL_PORTS, workers=LABEL_WORKERS,
                    ckpt_path=f"./results/label5_epoch0_init_{arg1}_{RUN_TAG}.ckpt.pkl",
                    sample_size=10,
                )
                result_all = {
                    "instructions":    instructions,
                    "persona":         personas,
                    "accuracy":        accuracy_list,
                    "per_patient_acc": _pp_acc_list,
                    "patients_5_info": [
                        {"hadm_id": p.get("hadm_id"), "diagnosis": p.get("diagnosis")}
                        for p in patients_5
                    ],
                }
                with open(label_path, "wb") as f:
                    pickle.dump(result_all, f)
                print(f"[MAIN] Epoch 0 labels saved → {label_path}")

            if label_only:
                print("--label-only flag set: labeling complete, exiting.")
                return

            # Make sure result_all is always populated (e.g. when labels were
            # loaded from disk), so epoch >= 1 can extend it consistently.
            result_all = {
                "instructions":   instructions,
                "persona":        personas,
                "accuracy":       accuracy_list,
            }

            data       = instructions
            rewards    = accuracy_list
            ave_reward = np.mean(rewards)
            print(f"Epoch {epoch + 1} - Average Reward of samples_{len(rewards)}: {ave_reward}")

            # Build fixed eval set from labeled data (used every outer epoch)
            _rng = random.Random(42)
            _eval_idx = _rng.sample(range(len(instructions)), min(EVAL_N, len(instructions)))
            _eval_set = [(instructions[i], personas[i]) for i in _eval_idx]

            doctor_path = model_name
            model_doctor = model_name
            # TO HERE
        else:
            # ------------------------------------------------------------------
            # Epoch 1+: generate a FRESH batch of instructions with the current
            # model, label them, then force a decaying fraction of the batch to
            # be exploration (generate_examples_exp, explicitly conditioned to
            # differ from the known-good top-10) instead of reusing the
            # previous epoch's own eval output as training data. Recovered from
            # main_v2.py — without this the self-generated loop has no source
            # of new information and just reinforces whatever the policy
            # already does (rollout/eval sample counts intentionally left
            # unchanged from the current 10-patient methodology).
            # ------------------------------------------------------------------
            num_sample = 1000

            _gen_model = getattr(model_doctor, "base_model", model_doctor)
            if isinstance(_gen_model, str):
                print(f"[TRAIN DATA] Loading model from checkpoint: {_gen_model}", flush=True)
                _gen_model = AutoModelForCausalLM.from_pretrained(
                    _gen_model, torch_dtype=torch.bfloat16, device_map="auto"
                )

            instruction_new_list = generate_examples(
                tokenizer, num_of_examples=num_sample, model=_gen_model, max_length=300,
                ckpt_path=f"./results/gen_ckpt_epoch{epoch}_train_{arg1}_{RUN_TAG}.pkl",
                save_every=50,
            )
            personas_new = [persona] * len(instruction_new_list)
            acc_new, pp_acc_new = label_instructions_5patients(
                instruction_new_list, personas_new, patients_5, EVAL_PORTS, workers=8,
                ckpt_path=f"./results/label5_epoch{epoch}_train_{arg1}_{RUN_TAG}.ckpt.pkl",
                sample_size=10,
            )
            print(f"[TRAIN DATA] epoch={epoch}: generated+labeled {len(instruction_new_list)}"
                  f" fresh instructions", flush=True)

            sorted_indices = sorted(range(len(acc_new)), key=lambda i: acc_new[i], reverse=True)
            top10_indices  = sorted_indices[:10]
            top10_rewards  = [acc_new[i] for i in top10_indices]
            if len(top10_rewards) < 10 or sum(top10_rewards) / len(top10_rewards) < 0.7:
                print(f"[WARN] Epoch {epoch}: top-10 mean acc="
                      f"{sum(top10_rewards)/max(len(top10_rewards),1):.3f} < 0.7", flush=True)
            good_instructions = [instruction_new_list[i] for i in top10_indices]

            # Epsilon-decay exploration split (main_v2.py semantics)
            epsilon         = 0.2 * 0.9 ** epoch
            num_exploration = int(num_sample * epsilon)
            num_keep        = max(0, num_sample - num_exploration)

            new_instructions = list(instruction_new_list[:num_keep])
            new_rewards      = list(acc_new[:num_keep])
            all_new_pp_acc   = list(pp_acc_new[:num_keep])

            if num_exploration > 0 and good_instructions:
                sampled_good = random.sample(good_instructions, min(3, len(good_instructions)))
                exp_instructions = generate_examples_exp(
                    tokenizer, num_of_examples=num_exploration, model=_gen_model,
                    good_instructions=sampled_good, max_length=300,
                )
                exp_personas = [persona] * len(exp_instructions)
                exp_acc, exp_pp_acc = label_instructions_5patients(
                    exp_instructions, exp_personas, patients_5, EVAL_PORTS, workers=8,
                    ckpt_path=f"./results/label5_epoch{epoch}_exp_{arg1}_{RUN_TAG}.ckpt.pkl",
                    sample_size=10,
                )
                new_instructions += list(exp_instructions)
                new_rewards      += list(exp_acc)
                all_new_pp_acc   += list(exp_pp_acc)
                print(f"[TRAIN DATA] epoch={epoch}: exploration={len(exp_instructions)}"
                      f" (epsilon={epsilon:.3f}) mean_acc={float(np.mean(exp_acc)):.4f}", flush=True)

            # Free the generation model before this epoch's own trlx.train()
            # call allocates a fresh one — trlx reloads from
            # default_config['model']['model_path'] on disk regardless, so
            # model_doctor/_gen_model aren't needed past this point. Without
            # this, the previous epoch's model stays resident in memory
            # through the next epoch's (much heavier) training call.
            del _gen_model, model_doctor
            gc.collect()
            torch.cuda.empty_cache()

            print(f"[TRAIN DATA] epoch={epoch} new_samples={len(new_rewards)}"
                  f" pre_train_mean={float(np.mean(new_rewards)):.4f}", flush=True)

            result_new = {
                "persona":         persona,
                "instruction":     new_instructions,
                "reward":          new_rewards,
                "per_patient_acc": all_new_pp_acc,   # List[Dict[int, float]] — [n_inst] {patient_idx: acc}
                "patients_5_info": [
                    {"hadm_id": p.get("hadm_id"), "diagnosis": p.get("diagnosis")}
                    for p in patients_5
                ],
            }
            with open(f"instruction_persona_panda_{arg1}_{epoch}_{RUN_TAG}.pkl", "wb") as f:
                pickle.dump(result_new, f)

            # Combine with cumulative dataset
            data    = data + new_instructions
            rewards = rewards + new_rewards
            personas = personas + [persona] * len(new_instructions)

            result_all = {
                "instructions":   data,
                "persona":        personas,
                "accuracy":       rewards,
            }

        # Training the model using TRLX
        print("Start doctor train")

        rewards_arr  = np.array([r if r is not None else 0.0 for r in rewards], dtype=np.float32)
        r_mean, r_std = float(rewards_arr.mean()), float(rewards_arr.std())
        r_std = max(r_std, 1e-8)
        rewards_norm = ((rewards_arr - r_mean) / r_std).tolist()
        print(f"Reward stats: mean={r_mean:.4f}, std={r_std:.4f} → normalized to N(0,1)")

        if epoch == 0:
            # ── Epoch 0: 1-epoch trlx.train() on the pre-labeled dataset ──
            # Train exactly one pass, then save a checkpoint preserving ILQL heads.
            # Epoch 1+ will continue from this checkpoint (generate→eval→train loop).
            _e0_eval_path = f"./results/epoch0_eval_{arg1}_{RUN_TAG}.pkl"
            _temp_ckpt_ready = os.path.isfile(os.path.join(TEMP_CKPT, "config.json"))
            _e0_eval_ready = os.path.isfile(_e0_eval_path)

            if _temp_ckpt_ready and _e0_eval_ready:
                # 학습 + eval(1000개 생성→acc) 둘 다 이미 끝난 상태 → 완전히 스킵
                print(f"[EPOCH0] Checkpoint exists at {TEMP_CKPT}, skipping epoch 0 training.",
                      flush=True)
                with open(_e0_eval_path, "rb") as _pf:
                    _e0 = pickle.load(_pf)
                ave_reward = float(np.mean(_e0["reward"]))
                _e0_pp = _e0.get("per_patient_acc", [])
                _per_patient_e0 = _per_diagnosis_acc(patients_5, _e0_pp)
                epoch_acc_log.append({"epoch": 0, "mean_acc": ave_reward,
                                      "per_patient": _per_patient_e0})
                print(f"[EPOCH0] Loaded epoch0 eval: mean_acc={ave_reward:.4f}", flush=True)
                default_config['model']['model_path'] = TEMP_CKPT
                model_doctor = TEMP_CKPT
                best_reward = ave_reward  # doctor 없으므로 save 스킵
                print(f"[EPOCH0] Checkpoint exists at {TEMP_CKPT}. Skipping to epoch 1.",
                      flush=True)
                print(f"Finished Epoch 1, moving to Epoch 2")
                _save_epoch_acc_log()
                continue

            # ── Epoch 0: NUM_INNER_EPOCHS "warm restart" passes over the same
            #             initial dataset. Each inner epoch is its own fresh
            #             trlx.train() call (optimizer/scheduler reset, model
            #             weights carried over) for ~1 data pass, immediately
            #             evaluated, and the BEST-scoring inner epoch's
            #             checkpoint (not necessarily the last one) is what
            #             epoch 1+ continues from. Recovered from main_v2.py's
            #             NUM_INNER_EPOCHS=10 structure — total step budget
            #             here (~5 × steps_per_inner) matches what a single
            #             continuous 10000-step run already used, so this
            #             isn't more compute, just restructured.
            NUM_INNER_EPOCHS = 5
            EVAL_GEN_N = 1000               # instructions to generate per eval
            _orig_model_path = default_config['model']['model_path']
            steps_per_inner = math.ceil(len(data) / default_config['train']['batch_size'])
            BEST_CKPT = f"{TEMP_CKPT}_best"

            _inner_log_path = f"./results/epoch0_inner_log_{arg1}_{RUN_TAG}.json"
            try:
                with open(_inner_log_path) as _f:
                    _inner_log = json.load(_f)
            except (FileNotFoundError, json.JSONDecodeError):
                _inner_log = []
            _done_inner = {e["inner_epoch"] for e in _inner_log}
            best_inner_acc = max((e["mean_acc"] for e in _inner_log), default=-1.0)
            if _inner_log:
                print(f"[EPOCH0] Resuming: {len(_done_inner)}/{NUM_INNER_EPOCHS} inner epochs "
                      f"already done, best_acc so far={best_inner_acc:.4f}", flush=True)

            for inner_ep in range(NUM_INNER_EPOCHS):
                if inner_ep in _done_inner:
                    print(f"[EPOCH0] Inner epoch {inner_ep + 1}/{NUM_INNER_EPOCHS} already done — skip",
                          flush=True)
                    continue
                print(f"[EPOCH0] Inner epoch {inner_ep + 1}/{NUM_INNER_EPOCHS} (warm restart)", flush=True)
                # Continue from whatever TEMP_CKPT currently holds (the previous
                # inner epoch's result), or the base model for the very first one.
                default_config['model']['model_path'] = (
                    TEMP_CKPT if os.path.isfile(os.path.join(TEMP_CKPT, "config.json"))
                    else _orig_model_path
                )

                # Per-inner-epoch trlx checkpoint folder (for crash-resume within
                # this inner epoch's own ~steps_per_inner budget). Flat
                # checkpoint_XXXXX naming, same mechanism as before, just scoped
                # per inner epoch instead of shared across all of epoch 0.
                EPOCH0_TRAIN_CKPT_DIR = f"./ckpts_trlx_epoch0_{arg1}_{RUN_TAG}_inner{inner_ep}"
                EPOCH0_TRAIN_CKPT_TMP = f"./ckpts_trlx_epoch0_{arg1}_{RUN_TAG}_inner{inner_ep}_tmp"
                TARGET_STEPS = steps_per_inner
                _PAD = len(str(TARGET_STEPS))
                os.makedirs(EPOCH0_TRAIN_CKPT_DIR, exist_ok=True)

                def _flat_checkpoints():
                    return sorted(
                        (d for d in os.listdir(EPOCH0_TRAIN_CKPT_DIR)
                         if d.startswith("checkpoint_") and d.split("_")[-1].isdigit()),
                        key=lambda d: int(d.split("_")[-1]),
                    )

                def _collect_tmp_into_flat(base_steps):
                    if not os.path.isdir(EPOCH0_TRAIN_CKPT_TMP):
                        return
                    _tmp_ckpts = sorted(
                        (d for d in os.listdir(EPOCH0_TRAIN_CKPT_TMP)
                         if d.startswith("checkpoint_") and d.split("_")[-1].isdigit()),
                        key=lambda d: int(d.split("_")[-1]),
                    )
                    for _d in _tmp_ckpts:
                        _true_step = base_steps + int(_d.split("_")[-1])
                        _new_name = f"checkpoint_{_true_step:0{_PAD}d}"
                        _src = os.path.join(EPOCH0_TRAIN_CKPT_TMP, _d)
                        _dst = os.path.join(EPOCH0_TRAIN_CKPT_DIR, _new_name)
                        if not os.path.exists(_dst):
                            shutil.move(_src, _dst)
                            print(f"[EPOCH0] 체크포인트 편입: {_d} → {_new_name}", flush=True)
                    shutil.rmtree(EPOCH0_TRAIN_CKPT_TMP, ignore_errors=True)

                def _prune_old_checkpoints(keep=2):
                    _ckpts = _flat_checkpoints()
                    for _d in _ckpts[:-keep]:
                        _path = os.path.join(EPOCH0_TRAIN_CKPT_DIR, _d)
                        shutil.rmtree(_path, ignore_errors=True)
                        print(f"[EPOCH0] 오래된 체크포인트 삭제: {_d}", flush=True)

                _existing = _flat_checkpoints()
                done_steps = int(_existing[-1].split("_")[-1]) if _existing else 0
                _collect_tmp_into_flat(done_steps)
                _prune_old_checkpoints(keep=2)

                _existing = _flat_checkpoints()
                done_steps = int(_existing[-1].split("_")[-1]) if _existing else 0
                if _existing:
                    _resume_path = os.path.join(EPOCH0_TRAIN_CKPT_DIR, _existing[-1])
                    default_config['model']['model_path'] = _resume_path
                    print(f"[EPOCH0] inner {inner_ep}: 누적 {done_steps} step 지점에서 재개: "
                          f"{_resume_path}", flush=True)

                remaining_steps = max(TARGET_STEPS - done_steps, 1)
                default_config['train']['total_steps'] = remaining_steps
                default_config['train']['checkpoint_interval'] = 1000
                default_config['train']['checkpoint_dir'] = EPOCH0_TRAIN_CKPT_TMP
                print(f"[EPOCH0] inner {inner_ep}: 목표 {TARGET_STEPS} step 중 {done_steps} step 완료 — "
                      f"이번엔 {remaining_steps} step 진행", flush=True)

                config = TRLConfig.update(default_config, {})
                print(config)
                doctor = trlx.train(
                    config=config,
                    samples=data,
                    rewards=rewards_norm,
                    eval_prompts=data[:2],
                ).model

                _collect_tmp_into_flat(done_steps)
                _prune_old_checkpoints(keep=2)
                _save_with_heads(doctor, TEMP_CKPT)

                # ── Eval: rank 0만 생성 + rollout 수행 ──
                _unwrapped = doctor.module if hasattr(doctor, "module") else doctor
                _gen_model = getattr(_unwrapped, "base_model", _unwrapped)
                print(f"[EVAL] inner_epoch={inner_ep + 1}: generating {EVAL_GEN_N} instructions ...",
                      flush=True)
                _eval_insts = generate_examples(
                    tokenizer,
                    num_of_examples=EVAL_GEN_N,
                    model=_gen_model,
                    max_length=300,
                    ckpt_path=f"./results/gen_ckpt_epoch0_inner{inner_ep}_{arg1}_{RUN_TAG}.pkl",
                    save_every=50,
                )
                _eval_personas = [persona] * len(_eval_insts)
                print(f"[EVAL] inner_epoch={inner_ep + 1}: rolling out {len(_eval_insts)} instructions"
                      f" on ports {EVAL_PORTS} ...", flush=True)
                _eval_acc, _eval_pp_acc = label_instructions_5patients(
                    _eval_insts, _eval_personas, patients_5, EVAL_PORTS, workers=8,
                    ckpt_path=f"./results/label5_epoch0_inner{inner_ep}_{arg1}_{RUN_TAG}.ckpt.pkl",
                    sample_size=10,
                )
                _eval_acc_mean = float(np.mean(_eval_acc))
                _per_patient_e0 = _per_diagnosis_acc(patients_5, _eval_pp_acc)
                print(f"[EVAL] inner_epoch={inner_ep + 1} eval_acc={_eval_acc_mean:.4f}", flush=True)
                for _diag, _m in _per_patient_e0.items():
                    print(f"  [{_diag}] acc={_m:.3f}", flush=True)
                try:
                    wandb.define_metric("eval/*", step_metric="eval_step")
                    wandb.log({
                        "eval_step": inner_ep, "inner_epoch": inner_ep + 1, "eval/acc": _eval_acc_mean,
                        **{f"eval/{d.replace(' ', '_')}_acc": m for d, m in _per_patient_e0.items()},
                    })
                except Exception as e:
                    print(f"[EVAL] wandb.log 실패(무시하고 결과는 계속 저장): {e}", flush=True)

                os.makedirs("./results", exist_ok=True)
                _inner_eval_path = f"./results/epoch0_eval_inner{inner_ep}_{arg1}_{RUN_TAG}.pkl"
                with open(_inner_eval_path, "wb") as _pf:
                    pickle.dump({
                        "instruction":     _eval_insts,
                        "reward":          _eval_acc,
                        "per_patient_acc": _eval_pp_acc,
                        "patients_5_info": [
                            {"hadm_id": _p.get("hadm_id"), "diagnosis": _p.get("diagnosis")}
                            for _p in patients_5
                        ],
                    }, _pf)

                if _eval_acc_mean > best_inner_acc:
                    best_inner_acc = _eval_acc_mean
                    if os.path.exists(BEST_CKPT):
                        shutil.rmtree(BEST_CKPT)
                    shutil.copytree(TEMP_CKPT, BEST_CKPT)
                    print(f"[EPOCH0] New best: inner_epoch={inner_ep + 1} acc={_eval_acc_mean:.4f}",
                          flush=True)

                _inner_log.append({
                    "inner_epoch": inner_ep, "mean_acc": _eval_acc_mean, "per_patient": _per_patient_e0,
                })
                with open(_inner_log_path, "w") as _f:
                    json.dump(_inner_log, _f, indent=2)

                # Free this inner epoch's model before the next one reloads a
                # fresh copy from TEMP_CKPT — without this, each of the 5
                # trlx.train() calls risks leaving the previous one's model
                # resident on GPU, accumulating toward OOM over the loop.
                del doctor, _unwrapped, _gen_model
                gc.collect()
                torch.cuda.empty_cache()

            # Promote the BEST inner epoch's checkpoint to TEMP_CKPT so epoch 1+
            # continues from the best-scoring pass, not just the last one.
            if os.path.isdir(BEST_CKPT):
                if os.path.exists(TEMP_CKPT):
                    shutil.rmtree(TEMP_CKPT)
                shutil.copytree(BEST_CKPT, TEMP_CKPT)
                print(f"[EPOCH0] Promoted best inner epoch (acc={best_inner_acc:.4f}) → {TEMP_CKPT}",
                      flush=True)

            best_entry = max(_inner_log, key=lambda e: e["mean_acc"])
            shutil.copy(
                f"./results/epoch0_eval_inner{best_entry['inner_epoch']}_{arg1}_{RUN_TAG}.pkl",
                _e0_eval_path,
            )
            epoch_acc_log.append({
                "epoch":       0,
                "mean_acc":    best_entry["mean_acc"],
                "per_patient": best_entry["per_patient"],
            })

            # epoch 1+가 이 체크포인트에서 이어 학습하도록 model path 고정.
            # `doctor` was freed at the end of each inner-epoch iteration above
            # (and even if it weren't, it'd be the LAST inner epoch's model, not
            # necessarily the BEST one) — point model_doctor at TEMP_CKPT (now
            # holding the promoted best checkpoint) so epoch 1's data-generation
            # step does a fresh disk reload of the actual best weights instead
            # of reusing a stale in-memory object.
            default_config['model']['model_path'] = TEMP_CKPT
            model_doctor = TEMP_CKPT
            # `doctor` was deleted at the end of each inner-epoch iteration;
            # reassign it to the checkpoint path so the shared "save if better"
            # block after this if/else (which references `doctor`) still works.
            doctor = TEMP_CKPT
            ave_reward = best_entry["mean_acc"]  # best_reward 기준을 best inner-epoch acc로 통일
            print(f"[EPOCH0] All {NUM_INNER_EPOCHS} inner epochs complete. Best acc={ave_reward:.4f}. "
                  f"Continuing to epoch 1+.", flush=True)

        else:
            # ── Epoch 1+: single trlx.train() over the extended dataset ──
            # model path is already set to TEMP_CKPT from the previous epoch
            default_config['train']['epochs'] = 1
            default_config['train']['total_steps'] = math.ceil(len(data) / default_config['train']['batch_size']) + 100
            config = TRLConfig.update(default_config, {})
            print(config)
            doctor = trlx.train(
                config=config,
                samples=data,
                rewards=rewards_norm,
                eval_prompts=data[:2],
            ).model

            # Save checkpoint (base model + ILQL heads) for next epoch
            _save_with_heads(doctor, TEMP_CKPT)
            default_config['model']['model_path'] = TEMP_CKPT
            model_doctor = doctor

            # Post-training eval: trained model로 1k 생성 → label → acc 기록
            _eval_model = getattr(model_doctor, "base_model", model_doctor)
            _post_insts = generate_examples(
                tokenizer, num_of_examples=1000, model=_eval_model, max_length=300,
                ckpt_path=f"./results/gen_ckpt_epoch{epoch}_post_{arg1}_{RUN_TAG}.pkl",
                save_every=50,
            )
            _post_personas = [persona] * len(_post_insts)
            _post_acc, _post_pp_acc = label_instructions_5patients(
                _post_insts, _post_personas, patients_5, EVAL_PORTS, workers=8,
                ckpt_path=f"./results/label5_epoch{epoch}_post_{arg1}_{RUN_TAG}.ckpt.pkl",
                sample_size=10,
            )
            ave_reward = float(np.mean(_post_acc))
            _per_patient_post = _per_diagnosis_acc(patients_5, _post_pp_acc)
            for diag, m in _per_patient_post.items():
                print(f"  [{diag}] acc={m:.3f}", flush=True)
            print(f"Epoch {epoch + 1} - Post-training acc: {ave_reward:.4f}", flush=True)
            wandb.log({
                "eval_step": epoch, "outer_epoch": epoch,
                "eval/post_train_acc": ave_reward,
                **{f"eval/{d.replace(' ', '_')}_acc": m for d, m in _per_patient_post.items()},
            })
            epoch_acc_log.append({
                "epoch":       epoch,
                "mean_acc":    ave_reward,
                "per_patient": _per_patient_post,
            })

            # 다음 epoch이 이 결과를 재사용해서 똑같은 모델로 또 생성+라벨링하는
            # 중복 작업을 하지 않도록 저장 (epoch0_eval_*.pkl과 같은 포맷)
            os.makedirs("./results", exist_ok=True)
            with open(f"./results/posteval_epoch{epoch}_{arg1}_{RUN_TAG}.pkl", "wb") as _pf:
                pickle.dump({
                    "instruction":     _post_insts,
                    "reward":          _post_acc,
                    "per_patient_acc": _post_pp_acc,
                    "patients_5_info": [
                        {"hadm_id": p.get("hadm_id"), "diagnosis": p.get("diagnosis")}
                        for p in patients_5
                    ],
                }, _pf)

        # Save the model if it performs better
        if ave_reward > best_reward:
            _best_dst = f"./ckpts_panda_doctor_case_{ave_reward}_{persona}_{RUN_TAG}"
            if isinstance(doctor, str):
                # epoch 0: doctor was freed after each inner epoch: the winning
                # checkpoint already sits on disk (promoted to TEMP_CKPT) —
                # just copy it rather than needing a live model object.
                if os.path.exists(_best_dst):
                    shutil.rmtree(_best_dst)
                shutil.copytree(doctor, _best_dst)
                print(f"[SAVE] Checkpoint (copied from {doctor}) → {_best_dst}", flush=True)
            else:
                _save_with_heads(doctor, _best_dst)
            best_reward = ave_reward

        print(f"Finished Epoch {epoch + 1}, moving to Epoch {epoch + 2}")
        _save_epoch_acc_log()

    # ── 전체 epoch accuracy 플롯 저장 (최종 확인용, 루프 안에서 이미 매 epoch 저장됨) ──
    _save_epoch_acc_log()

    # ── 터미널 epoch accuracy summary 출력 ───────────────────────────────────
    print("\n" + "="*60)
    print("=== EPOCH ACCURACY SUMMARY ===")
    print("="*60)
    for entry in epoch_acc_log:
        ep   = entry["epoch"]
        mean = entry["mean_acc"]
        print(f"  Epoch {ep}  mean_acc={mean:.4f}")
        if entry.get("per_patient"):
            for diag, acc in entry["per_patient"].items():
                print(f"    [{diag:<35}] acc={acc:.3f}")
    print("="*60, flush=True)


if __name__ == "__main__":
    main()
