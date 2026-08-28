#!/usr/bin/env python3
"""
eval_base_acc.py
================
Base Llama acc measurement for the x=0 plot point.

Generates N new (instruction, persona) pairs by calling the base Llama vLLM
to produce instructions (same prompt as training), then evaluates each with
dialogue(). Gives a truly held-out baseline not from instruction_initial.pkl.

Usage:
  python eval_base_acc.py --n 200 --workers 8 --vllm_port 8000 --out results/base_acc.json

Quick smoke test:
  python eval_base_acc.py --n 10 --workers 4
"""

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(__file__))
from run_rollout_reward import dialogue

# ── Persona pool (same as training) ──────────────────────────────────────────
CEFR_TYPES        = ["A", "B", "C"]
PERSONALITY_TYPES = ["plain", "verbose", "pleasing", "impatient", "distrust", "overanxious"]
RECALL_LEVELS     = ["low", "high"]
DAZED_LEVELS      = ["normal", "high"]

def sample_persona(rng: random.Random) -> dict:
    return {
        "cefr_type":         rng.choice(CEFR_TYPES),
        "personality_type":  rng.choice(PERSONALITY_TYPES),
        "recall_level_type": rng.choice(RECALL_LEVELS),
        "dazed_level_type":  rng.choice(DAZED_LEVELS),
    }


# ── Instruction generation via vLLM OpenAI API ───────────────────────────────
SYSTEM_PROMPT = """
You are an expert prompt engineer for ED medical dialogue agents.
Design additional doctor-agent instructions that improve diagnostic accuracy.
The doctor interacts with patients who vary in language proficiency, personality, medical history recall, and dazedness.
The instructions should help the doctor adapt to these patient characteristics while efficiently gathering clinically useful information.
Each instruction must be unique and non-overlapping with the others; avoid repeating the same idea in different wording.
Dont't mention about the patient's persona in the instructions, such as for the patient with such persona, do this, do that.
Output only the requested numbered instructions. Keep them concise, practical, and directly insertable into the doctor prompt.
""".strip()

USER_PROMPT = """
Given the ED doctor-agent prompt below, write 10 additional instructions numbered 5–14.
Goal: improve diagnostic accuracy while helping the doctor communicate effectively with a simulated patient agent who has a specific persona, including language proficiency, personality, medical history recall ability, and dazedness level.
Output only instructions 5–14. Do not rewrite the original prompt.

[DOCTOR PROMPT]
You are playing the role of a kind and patient doctor. Your task is to consult with a patient and gather information about their symptoms and history to make an initial diagnosis. You can ask up to 20 rounds of questions before reaching your conclusion.
Guidelines:
1. Gather the patient's medical history, which typically includes:
• Chief Complaint: Use the OLD CARTS framework implicitly, without explicitly mentioning each step.
• Basic Information: Age, gender, and other relevant demographics.
• Past Medical History: Previous illnesses, surgeries, or chronic conditions.
• Allergies: Known allergies to medications, foods, or other substances.
• Medications: Current or recent medications, including supplements.
• Social History: Lifestyle factors such as smoking, alcohol use, drug use, and mental health.
• Family History: Significant or hereditary health conditions present in the family.
2. Your responses should be 1–3 sentences long.
3. Avoid asking about lab test results or medical imaging.
4. Once you have gathered enough information or if the patient declines further discussion, provide the top 3 differential diagnoses based on the information collected so far. Use the following format: "[DDX] (list of differential diagnoses)".
""".strip()


def _gen_one_instruction(args):
    idx, vllm_port, seed_val = args
    import urllib.request
    payload = json.dumps({
        "model": "Llama-3.1-8B-Instruct",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": USER_PROMPT},
        ],
        "max_tokens": 400,
        "temperature": 0.7,
        "seed": seed_val,
    }).encode()
    req = urllib.request.Request(
        f"http://localhost:{vllm_port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        resp = json.loads(r.read())
    return idx, resp["choices"][0]["message"]["content"].strip()


def generate_instructions_via_vllm(n: int, vllm_port: str, seed: int = 42,
                                    workers: int = 8) -> list[str]:
    """Generate n instructions using base Llama vLLM (parallel)."""
    rng = random.Random(seed)
    seeds = [rng.randint(0, 99999) for _ in range(n)]
    tasks = [(i, vllm_port, s) for i, s in enumerate(seeds)]
    instructions = [None] * n
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_gen_one_instruction, t): t[0] for t in tasks}
        for fut in as_completed(futures):
            idx, text = fut.result()
            instructions[idx] = text
            done += 1
            if done % 20 == 0:
                print(f"  Generated {done}/{n} instructions", flush=True)
    print(f"  Generated {n}/{n} instructions", flush=True)
    return instructions


# ── Evaluation ────────────────────────────────────────────────────────────────
def eval_one(args):
    idx, inst, persona, vllm_port = args
    try:
        acc, _ = dialogue(inst, persona, n_rollouts=1, seed=idx * 137,
                          vllm_port=vllm_port)
        return idx, float(round(acc))
    except Exception as e:
        print(f"[WARN] idx={idx}: {e}", flush=True)
        return idx, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n",          type=int, default=200,
                        help="Number of (instruction, persona) pairs to evaluate")
    parser.add_argument("--workers",    type=int, default=8)
    parser.add_argument("--vllm_port",  default="8000")
    parser.add_argument("--gen_seed",   type=int, default=42)
    parser.add_argument("--out",        default="results/base_acc.json")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    print(f"=== Base Llama acc measurement (n={args.n}) ===", flush=True)

    # 1) Generate instructions
    print(f"\n[1] Generating {args.n} instructions via vLLM port {args.vllm_port}...",
          flush=True)
    t0 = time.time()
    instructions = generate_instructions_via_vllm(args.n, args.vllm_port, args.gen_seed,
                                                   workers=args.workers)
    print(f"  Done in {time.time()-t0:.0f}s", flush=True)

    # 2) Sample personas
    rng = random.Random(args.gen_seed)
    personas = [sample_persona(rng) for _ in range(args.n)]

    # 3) Evaluate
    print(f"\n[2] Evaluating {args.n} pairs (workers={args.workers})...", flush=True)
    t0 = time.time()
    results = [None] * args.n
    tasks = [(i, inst, p, args.vllm_port)
             for i, (inst, p) in enumerate(zip(instructions, personas))]

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(eval_one, t): t[0] for t in tasks}
        for fut in as_completed(futures):
            idx, acc = fut.result()
            results[idx] = acc
            done += 1
            elapsed = time.time() - t0
            remaining = (args.n - done) / (done / elapsed) if done > 0 else 0
            rm, rs = divmod(int(remaining), 60)
            print(f"  [{done}/{args.n}]  acc={acc}  ~{rm}m{rs:02d}s remaining",
                  flush=True)

    valid = [r for r in results if r is not None]
    mean_acc = sum(valid) / len(valid)

    print(f"\n=== Result ===")
    print(f"  n_valid={len(valid)}/{args.n}")
    print(f"  mean_acc={mean_acc:.4f}")

    with open(args.out, "w") as f:
        json.dump({
            "n": args.n,
            "n_valid": len(valid),
            "mean_acc": mean_acc,
            "results": results,
            "instructions": instructions,
        }, f, indent=2)
    print(f"\nSaved → {args.out}", flush=True)


if __name__ == "__main__":
    main()
