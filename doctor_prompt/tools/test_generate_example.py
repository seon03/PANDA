"""Test generate_examples / generate_examples_persona with Llama 3.1 8B.

  export HF_TOKEN='hf_...'
  unset USE_CPU
  unset CUDA_VISIBLE_DEVICES

  GPU (default): parallel 4-bit, 4 workers — one 8B model per GPU (0,1,2,3)
    python test_generate_example.py
  GPU sequential:  PARALLEL_GPUS=0 ALL_GPU_IDS=0  (single GPU; 8B fits on one card)
  More GPUs/worker: GPUS_PER_WORKER=2  (only helps large models; 8B stays on 1 GPU/worker)
  CPU:             USE_CPU=1 PARALLEL_GPUS=0

  Override model:  DEFAULT_MODEL=meta-llama/Llama-3.3-70B-Instruct python ...
  Quick test:      MAX_PERSONA_COMBOS=8
  Writes one pickle per run: OUTPUT_DIR/results_<timestamp>.pkl
"""

import json
import math
import os
import pickle
import shutil
import sys
import tempfile
import time
from datetime import datetime
from itertools import product
from multiprocessing import Process

from hf_paths import setup_hf_cache

setup_hf_cache()

DEFAULT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"

USE_CPU = os.environ.get("USE_CPU", "0") == "1"
if USE_CPU:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

ALL_GPU_IDS = os.environ.get("ALL_GPU_IDS", "0,1,2,3")
PARALLEL_GPUS = os.environ.get("PARALLEL_GPUS", "1") != "0"
CPU_MODEL = os.environ.get("CPU_MODEL", DEFAULT_MODEL)
# 8B 4-bit fits on one GPU; default 1 worker per GPU so all 4 cards stay busy.
GPUS_PER_WORKER = int(os.environ.get("GPUS_PER_WORKER", "1"))
STAGGER_LOAD_SEC = int(os.environ.get("STAGGER_LOAD_SEC", "90"))
NUM_EXAMPLES = 50
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "512" if USE_CPU else "2048"))
OUTPUT_DIR = os.environ.get(
    "OUTPUT_DIR", "./test_outputs"
)
MAX_PERSONA_COMBOS = int(os.environ.get("MAX_PERSONA_COMBOS", "0"))

PERSONA_KEYS = ("doc_personality", "personality", "cefr", "memory_recall_level", "dazed_level")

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


def parse_gpu_ids() -> list[int]:
    return [int(x.strip()) for x in ALL_GPU_IDS.split(",") if x.strip()]


def gpu_groups(gpu_ids: list[int], per_worker: int) -> list[str]:
    groups = []
    for i in range(0, len(gpu_ids), per_worker):
        g = gpu_ids[i : i + per_worker]
        if g:
            groups.append(",".join(str(x) for x in g))
    return groups


def build_persona_list() -> list[dict]:
    value_lists = [PERSONAS[k] for k in PERSONA_KEYS]
    personas = []
    for idx, values in enumerate(product(*value_lists), 1):
        if MAX_PERSONA_COMBOS > 0 and idx > MAX_PERSONA_COMBOS:
            break
        personas.append(dict(zip(PERSONA_KEYS, values)))
    return personas


def save_results_pkl(pkl_path: str, examples_base, results_by_persona: list) -> None:
    all_entries = [{"persona": {}, "examples": examples_base}] + results_by_persona
    personas, instructions = [], []
    for entry in all_entries:
        for ex in entry["examples"]:
            personas.append(entry["persona"])
            instructions.append(ex)
    results = {"persona": personas, "instructions": instructions}
    tmp = pkl_path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(results, f)
    os.replace(tmp, pkl_path)
    print(f"Saved {len(instructions)} instruction(s) -> {pkl_path}", flush=True)


def _read_jsonl(path: str) -> list[dict]:
    if not os.path.isfile(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def merge_worker_results(
    jsonl_files: list[str], baseline_json_path: str | None
) -> tuple[list | None, list[dict]]:
    examples_base = None
    if baseline_json_path and os.path.isfile(baseline_json_path):
        with open(baseline_json_path, encoding="utf-8") as f:
            examples_base = json.load(f)
    merged: list[dict] = []
    for path in jsonl_files:
        merged.extend(_read_jsonl(path))
    return examples_base, merged


def chunk_evenly(items: list, n: int) -> list[list]:
    if n <= 0:
        return [items]
    k, rem = divmod(len(items), n)
    chunks, start = [], 0
    for i in range(n):
        size = k + (1 if i < rem else 0)
        chunks.append(items[start : start + size])
        start += size
    return chunks


def run_parallel(personas: list, gpu_ids: list[int]) -> tuple[list, list[dict]]:
    from parallel_persona import gpu_worker_main

    groups = gpu_groups(gpu_ids, GPUS_PER_WORKER)
    n_workers = min(len(groups), len(personas)) or 1
    if len(personas) < n_workers:
        n_workers = len(personas)
    groups = groups[:n_workers]
    chunks = chunk_evenly(personas, n_workers)

    print(
        f"\nParallel: {n_workers} process(es), GPU groups {groups}\n"
        f"Chunk sizes: {[len(c) for c in chunks]}\n"
        f"Stagger {STAGGER_LOAD_SEC}s between starts\n",
        flush=True,
    )

    worker_dir = tempfile.mkdtemp(prefix="persona_workers_")
    baseline_json = os.path.join(worker_dir, "worker_0_baseline.json")
    processes = []
    jsonl_files = []

    try:
        for wi, (cuda_dev, chunk) in enumerate(zip(groups, chunks)):
            if not chunk:
                continue
            jsonl_path = os.path.join(worker_dir, f"worker_{wi}.jsonl")
            jsonl_files.append(jsonl_path)
            p = Process(
                target=gpu_worker_main,
                args=(
                    cuda_dev,
                    chunk,
                    NUM_EXAMPLES,
                    MAX_NEW_TOKENS,
                    DEFAULT_MODEL,
                    jsonl_path,
                    f"worker-{wi}",
                    wi == 0,
                    baseline_json if wi == 0 else None,
                ),
            )
            p.start()
            processes.append(p)
            if wi < len(groups) - 1:
                time.sleep(STAGGER_LOAD_SEC)

        for p in processes:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Worker failed with exit code {p.exitcode}")

        examples_base, merged = merge_worker_results(jsonl_files, baseline_json)
        if examples_base is None:
            raise RuntimeError("Baseline missing from worker-0 output")
        return examples_base, merged
    finally:
        shutil.rmtree(worker_dir, ignore_errors=True)


def run_sequential(personas: list, gpu_ids: list[int]) -> tuple[list, list[dict]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from doctor_function import generate_examples, generate_examples_persona

    model_name = CPU_MODEL if USE_CPU else DEFAULT_MODEL
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    if USE_CPU:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, token=token)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        print(f"Loading on CPU: {model_name} (float32, low_cpu_mem_usage)", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="cpu",
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            token=token,
        )
        model.eval()
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpu_ids)
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        if not torch.cuda.is_available():
            sys.exit("CUDA not available. Use USE_CPU=1 for CPU-only runs.")

        from parallel_persona import _load_4bit

        n_gpu = torch.cuda.device_count()
        print(
            f"Loading on GPU (4-bit): {model_name}  "
            f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}",
            flush=True,
        )
        model, tokenizer = _load_4bit(model_name, token, n_gpu)

    examples_base = generate_examples(
        tokenizer, NUM_EXAMPLES, model, max_length=MAX_NEW_TOKENS
    )
    results_by_persona = []
    for idx, persona in enumerate(personas, 1):
        print(f"\n[{idx}/{len(personas)}] {persona}", flush=True)
        t0 = time.time()
        ex = generate_examples_persona(
            tokenizer, persona, NUM_EXAMPLES, model, max_length=MAX_NEW_TOKENS
        )
        print(f"  persona finished in {time.time() - t0:.1f}s", flush=True)
        results_by_persona.append({"persona": persona, "examples": ex})
    return examples_base, results_by_persona


if __name__ == "__main__":
    import multiprocessing as mp

    mp.set_start_method("spawn", force=True)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    gpu_ids = parse_gpu_ids()
    personas = build_persona_list()

    n_total = math.prod(len(PERSONAS[k]) for k in PERSONA_KEYS)
    print(f"Personas to run: {len(personas)} / {n_total}")
    if USE_CPU:
        print(f"Device: CPU  model={CPU_MODEL}  max_new_tokens={MAX_NEW_TOKENS}")
        n_gen = len(personas) * NUM_EXAMPLES + NUM_EXAMPLES
        print(
            f"CPU note: {n_gen} generations total ({len(personas)} personas × "
            f"{NUM_EXAMPLES} examples). CPU inference can take minutes per "
            f"example — not stuck if no new lines yet. "
            f"Use MAX_PERSONA_COMBOS=2 for quick tests.",
            flush=True,
        )
    else:
        groups = gpu_groups(gpu_ids, GPUS_PER_WORKER)
        n_w = min(len(groups), len(personas) or 1) if PARALLEL_GPUS and gpu_ids and personas else 0
        mode = (
            f"parallel 4-bit, {n_w} worker(s), GPU groups {groups[:n_w]}"
            if n_w
            else f"sequential 4-bit on GPUs {gpu_ids} (one process — typically 1 GPU for 8B)"
        )
        print(f"Device: GPU  model={DEFAULT_MODEL}  {mode}")
        if PARALLEL_GPUS and GPUS_PER_WORKER > 1 and "8B" in DEFAULT_MODEL.upper():
            print(
                "Hint: 8B 4-bit usually loads on a single GPU per worker; "
                "use GPUS_PER_WORKER=1 to utilize all GPUs in parallel.",
                flush=True,
            )

    pkl_path = os.path.join(
        OUTPUT_DIR, f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
    )
    print(f"OUTPUT_DIR={OUTPUT_DIR}\nOutput pickle -> {pkl_path}")

    if USE_CPU:
        print("CPU mode (USE_CPU=1, sequential only)")
        examples_base, results_by_persona = run_sequential(personas, gpu_ids)
    elif PARALLEL_GPUS and gpu_ids and personas:
        print("GPU parallel mode (4-bit, 2 workers by default)", flush=True)
        examples_base, results_by_persona = run_parallel(personas, gpu_ids)
    else:
        print("GPU sequential mode (PARALLEL_GPUS=0)", flush=True)
        examples_base, results_by_persona = run_sequential(personas, gpu_ids)

    save_results_pkl(pkl_path, examples_base, results_by_persona)
