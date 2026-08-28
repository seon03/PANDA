#!/usr/bin/env python3
"""
vLLM start/stop cycle smoke test.

Usage:
  CUDA_VISIBLE_DEVICES=4,5,6,7 python test_vllm_cycle.py

Tests:
  1. start_vllm_instances() → all 4 ports ready
  2. quick inference on each port (single token)
  3. stop_vllm_instances() → ports no longer respond
  4. restart → ports ready again
  5. stop again
"""

import json
import os
import subprocess
import sys
import time
import urllib.request

_VLLM_MODEL = (
    "/mnt/.cache/huggingface/models/models--meta-llama--Llama-3.1-8B-Instruct"
    "/snapshots/0e9e39f249a16976918f6564b8830bc894c89659"
)
VLLM_PORTS = ["8000", "8001", "8002", "8003"]
VLLM_GPUS  = ["4",    "5",    "6",    "7"  ]
_vllm_procs: list = []


def _wait_vllm_ready(port: str, timeout: int = 300) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=2)
            elapsed = time.time() - t0
            print(f"  [OK] port {port} ready ({elapsed:.0f}s)", flush=True)
            return True
        except Exception:
            time.sleep(4)
    print(f"  [FAIL] port {port} not ready after {timeout}s", flush=True)
    return False


def start_vllm_instances() -> bool:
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
             "--model", _VLLM_MODEL,
             "--served-model-name", "Llama-3.1-8B-Instruct",
             "--dtype", "float16",
             "--max-model-len", "8192",
             "--gpu-memory-utilization", "0.8",
             "--port", port],
            env=env, stdout=log, stderr=log,
        )
        _vllm_procs.append(proc)
        print(f"  Started GPU={gpu} port={port} PID={proc.pid}", flush=True)

    ok = all(_wait_vllm_ready(p) for p in VLLM_PORTS)
    if ok:
        print(f"  All {len(VLLM_PORTS)} instances ready.", flush=True)
    return ok


def stop_vllm_instances() -> None:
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
    print("  All instances stopped.", flush=True)


def _check_port_dead(port: str) -> bool:
    try:
        urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=3)
        return False  # still alive
    except Exception:
        return True   # dead (good)


def infer_one(port: str) -> str:
    payload = json.dumps({
        "model": "Llama-3.1-8B-Instruct",
        "messages": [{"role": "user", "content": "Say hello in one word."}],
        "max_tokens": 5,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(
        f"http://localhost:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        resp = json.loads(r.read())
    return resp["choices"][0]["message"]["content"].strip()


def main():
    print("=" * 60)
    print("STEP 1: start vLLM instances")
    print("=" * 60)
    t0 = time.time()
    ok = start_vllm_instances()
    if not ok:
        print("[FAIL] Could not start vLLM. Check logs/vllm_port*.log")
        sys.exit(1)
    print(f"  → startup took {time.time()-t0:.0f}s\n")

    print("=" * 60)
    print("STEP 2: inference check on each port")
    print("=" * 60)
    all_ok = True
    for port in VLLM_PORTS:
        try:
            reply = infer_one(port)
            print(f"  [OK] port {port} → '{reply}'", flush=True)
        except Exception as e:
            print(f"  [FAIL] port {port} → {e}", flush=True)
            all_ok = False
    if not all_ok:
        print("[WARN] Some ports failed inference.")

    print()
    print("=" * 60)
    print("STEP 3: stop vLLM instances")
    print("=" * 60)
    stop_vllm_instances()
    dead = all(_check_port_dead(p) for p in VLLM_PORTS)
    print(f"  All ports dead: {dead}", flush=True)
    if not dead:
        print("  [WARN] Some ports still responding after stop!")

    print()
    print("=" * 60)
    print("STEP 4: restart vLLM instances")
    print("=" * 60)
    t0 = time.time()
    ok = start_vllm_instances()
    if not ok:
        print("[FAIL] Could not restart vLLM.")
        sys.exit(1)
    print(f"  → restart took {time.time()-t0:.0f}s\n")

    print("=" * 60)
    print("STEP 5: stop again")
    print("=" * 60)
    stop_vllm_instances()
    dead = all(_check_port_dead(p) for p in VLLM_PORTS)
    print(f"  All ports dead: {dead}", flush=True)

    print()
    print("=" * 60)
    print("DONE — vLLM start/stop cycle OK" if dead else "DONE — WARNING: ports still alive")
    print("=" * 60)


if __name__ == "__main__":
    main()
