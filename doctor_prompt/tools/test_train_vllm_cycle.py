#!/usr/bin/env python3
"""
학습 모델 올리고 내리고 / vLLM 켜고 내리고 사이클 테스트.

실제 generate_examples / label_instructions 대신 GPU 메모리만 확인.

Usage:
  CUDA_VISIBLE_DEVICES=4,5,6,7 /home/panda/miniconda3/envs/doctor_prompt/bin/python test_train_vllm_cycle.py
"""

import json
import os
import subprocess
import sys
import time
import urllib.request

import torch
from transformers import AutoModelForCausalLM

# ── config ────────────────────────────────────────────────────────────────────
GEN_MODEL_PATH = (
    "/mnt/.cache/huggingface/models/models--meta-llama--Llama-3.1-8B-Instruct"
    "/snapshots/0e9e39f249a16976918f6564b8830bc894c89659"
)
VLLM_PORTS = ["8000", "8001", "8002", "8003"]
VLLM_GPUS  = ["4",    "5",    "6",    "7"  ]
_vllm_procs: list = []


# ── GPU memory util ───────────────────────────────────────────────────────────
def gpu_mem():
    lines = []
    for i in range(torch.cuda.device_count()):
        used  = torch.cuda.memory_allocated(i) / 1024**3
        total = torch.cuda.get_device_properties(i).total_memory / 1024**3
        lines.append(f"GPU{i}(phys {4+i}): {used:.1f}/{total:.0f}GB")
    return "  |  ".join(lines)


def sep(title):
    print(f"\n{'='*60}", flush=True)
    print(f"  {title}", flush=True)
    print(f"{'='*60}", flush=True)


# ── vLLM helpers ─────────────────────────────────────────────────────────────
def _wait_vllm_ready(port, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=2)
            print(f"  [OK] port {port} ready ({time.time()-t0:.0f}s)", flush=True)
            return True
        except Exception:
            time.sleep(4)
    print(f"  [FAIL] port {port} timeout after {timeout}s — check logs/vllm_port{port}.log", flush=True)
    return False


def start_vllm():
    global _vllm_procs
    os.makedirs("logs", exist_ok=True)
    for port, gpu in zip(VLLM_PORTS, VLLM_GPUS):
        try:
            urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=2)
            print(f"  port {port} already up, reusing.", flush=True)
            _vllm_procs.append(None)
            continue
        except Exception:
            pass
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu
        env["TORCHDYNAMO_DISABLE"] = "1"
        log = open(f"logs/vllm_port{port}.log", "w")
        proc = subprocess.Popen(
            [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
             "--model", GEN_MODEL_PATH,
             "--served-model-name", "Llama-3.1-8B-Instruct",
             "--dtype", "float16",
             "--max-model-len", "8192",
             "--gpu-memory-utilization", "0.8",
             "--port", port],
            env=env, stdout=log, stderr=log,
        )
        _vllm_procs.append(proc)
        print(f"  Started GPU={gpu} port={port} PID={proc.pid}", flush=True)
    return all(_wait_vllm_ready(p) for p in VLLM_PORTS)


def stop_vllm():
    global _vllm_procs
    for proc in _vllm_procs:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
            print(f"  Stopped PID {proc.pid}", flush=True)
    _vllm_procs = []
    time.sleep(5)
    print("  All vLLM stopped.", flush=True)


def ping_vllm(port):
    try:
        payload = json.dumps({
            "model": "Llama-3.1-8B-Instruct",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 3, "temperature": 0.0,
        }).encode()
        req = urllib.request.Request(
            f"http://localhost:{port}/v1/chat/completions",
            data=payload, headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            resp = json.loads(r.read())
        return resp["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"ERROR: {e}"


# ── main cycle ────────────────────────────────────────────────────────────────
def main():
    sep("STEP 1: 학습 모델 올리기 (base generation 시뮬레이션)")
    print(f"  Before: {gpu_mem()}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        GEN_MODEL_PATH, torch_dtype=torch.bfloat16, device_map="auto"
    )
    print(f"  After load: {gpu_mem()}", flush=True)
    print("  → generate_examples() 완료 (시뮬레이션)", flush=True)

    sep("STEP 2: 학습 모델 내리기")
    del model
    torch.cuda.empty_cache()
    time.sleep(2)
    print(f"  After free: {gpu_mem()}", flush=True)

    sep("STEP 3: vLLM 4개 시작")
    t0 = time.time()
    ok = start_vllm()
    if not ok:
        print("[FAIL] vLLM startup failed. Aborting.")
        sys.exit(1)
    print(f"  Startup: {time.time()-t0:.0f}s", flush=True)
    print(f"  GPU mem with vLLM: {gpu_mem()}", flush=True)

    sep("STEP 4: base labeling 시뮬레이션 (inference ping)")
    for port in VLLM_PORTS:
        reply = ping_vllm(port)
        print(f"  port {port} → '{reply}'", flush=True)

    sep("STEP 5: vLLM 켠 채로 학습 모델 다시 올리기 (exp generation 시뮬레이션)")
    print(f"  Before reload: {gpu_mem()}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        GEN_MODEL_PATH, torch_dtype=torch.bfloat16, device_map="auto"
    )
    print(f"  After reload: {gpu_mem()}", flush=True)
    print("  → generate_examples_exp() 완료 (시뮬레이션)", flush=True)

    sep("STEP 6: 학습 모델 다시 내리기")
    del model
    torch.cuda.empty_cache()
    time.sleep(2)
    print(f"  After free: {gpu_mem()}", flush=True)

    sep("STEP 7: exp labeling 시뮬레이션 (inference ping)")
    for port in VLLM_PORTS:
        reply = ping_vllm(port)
        print(f"  port {port} → '{reply}'", flush=True)

    sep("STEP 8: vLLM 종료 → trlx.train() 직전 상태")
    stop_vllm()
    print(f"  GPU mem after stop: {gpu_mem()}", flush=True)

    sep("DONE")
    print("  전체 사이클 완료. trlx.train() 실행 가능 상태.", flush=True)


if __name__ == "__main__":
    main()
