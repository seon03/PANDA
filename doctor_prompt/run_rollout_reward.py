#!/usr/bin/env python3
"""
run_rollout_reward.py
=====================

Reward function: dialogue() generates N patient-doctor simulations for a fixed
case from scratch and returns the fraction of correct diagnoses (accuracy).

Usage
-----
As a script:
    VLLM_PORT=8009 JUDGE_PORT=8011 python run_rollout_reward.py

As a module:
    from run_rollout_reward import dialogue

    acc = dialogue(
        instruction="Ask one question per turn.",
        persona={"cefr_type": "B", "personality_type": "distrust",
                 "recall_level_type": "high", "dazed_level_type": "normal"},
        vllm_port="8009",
        judge_port="8011",
        n_rollouts=100,
        pool_size=16,
        save_path="outputs/rollout.jsonl",
        config_path="../PatientSim/src/config/base.yaml",  # 실제 기본값(_DEFAULT_CONFIG)과 동일
    )
"""

import os
import re
import sys
import copy
import json
import random
import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple

from omegaconf import OmegaConf
from openai import AsyncOpenAI

_PATIENTSIM_SRC = "../PatientSim/src"
if _PATIENTSIM_SRC not in sys.path:
    sys.path.insert(0, _PATIENTSIM_SRC)

from agent.patient_agent import PatientAgent
from utils import detect_termination, process_string, file_to_string
from models import vllm_model_setup

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai._base_client").setLevel(logging.WARNING)

_DEFAULT_CONFIG = "../PatientSim/src/config/base.yaml"
_VLLM_PORT_CANDIDATES = ("8011","8000","8005","8004", "8001")
_cfg_cache: Dict[str, Any] = {}  # keyed by config_path

# =============================================================================
# CONSTANTS
# =============================================================================

DOCTOR_GREET              = "Hello, how can I help you?"
PATIENT_MAX_TOKENS        = 128
DOCTOR_MAX_TOKENS         = 256
JUDGE_MAX_TOKENS          = 16
PATIENT_REWARD_MAX_TOKENS = 1024

_PATIENT_REWARD_PROMPT = """\
You are a patient who has just finished a medical consultation. You have the following characteristics:
{persona_description}

Evaluate the doctor strictly from the perspective of a patient with these characteristics. Focus on your experience during the consultation: whether you felt heard, understood, respected, informed, reassured, and confident in the doctor's assessment.
Rate the doctor on each criterion below using an integer score from 1 (very poor) to 5 (excellent).

Criteria:
1. Feel at ease: Did the doctor help you feel at ease?
2. Listening: Did your doctor listen to you carefully?
3. Assessment: Did your doctor properly assess your medical condition?
4. Honesty/Trust: Did your doctor appear honest and trustworthy?
5. Addressing concerns: Did the doctor notice and try to help with any concerns you had?
6. Confirming understanding: Did the doctor check if you understood what was going on?
7. Empathy: Did the doctor seem to understand how you were feeling?

Dialogue:
{dialogue}

Respond with exactly this format (one integer score per line, no extra text):
Feel at ease: <1-5>
Listening: <1-5>
Assessment: <1-5>
Honesty/Trust: <1-5>
Addressing concerns: <1-5>
Confirming understanding: <1-5>
Empathy: <1-5>
"""

_PERSONA_CEFR_DESC = {
    "A": "You have limited medical vocabulary and may not understand complex medical terms.",
    "B": "You have moderate understanding of medical terms but may need some clarification.",
    "C": "You are comfortable with medical terminology and can communicate clearly.",
}
_PERSONA_PERSONALITY_DESC = {
    "plain":       "You are straightforward and communicate in a neutral, matter-of-fact way.",
    "verbose":     "You tend to talk a lot and provide extensive details.",
    "pleasing":    "You are eager to please and tend to agree with the doctor.",
    "impatient":   "You are impatient and want quick, direct answers.",
    "distrust":    "You are skeptical and tend to distrust medical advice.",
    "overanxious": "You are highly anxious about your health and easily worried.",
}
_PERSONA_RECALL_DESC = {
    "low":  "You have difficulty remembering details of your symptoms and medical history.",
    "high": "You can clearly recall your symptoms and medical history.",
}
_PERSONA_DAZED_DESC = {
    "normal": "",
    "high":   "You feel confused and disoriented, making it hard to follow the conversation.",
}

def _build_persona_description(persona: dict) -> str:
    lines = [
        _PERSONA_CEFR_DESC.get(persona.get("cefr_type", "B"), ""),
        _PERSONA_PERSONALITY_DESC.get(persona.get("personality_type", "plain"), ""),
        _PERSONA_RECALL_DESC.get(persona.get("recall_level_type", "high"), ""),
        _PERSONA_DAZED_DESC.get(persona.get("dazed_level_type", "normal"), ""),
    ]
    return "\n".join(f"- {l}" for l in lines if l)

_PATIENT_REWARD_AXES = [
    "Feel at ease",
    "Listening",
    "Assessment",
    "Honesty/Trust",
    "Addressing concerns",
    "Confirming understanding",
    "Empathy",
]

_FINAL_INSTR_TEMPLATE = (
    "\n\n---\n"
    "[INSTRUCTION] When you have 0 rounds left, you MUST conclude the conversation: "
    "briefly summarize, thank the patient, and provide your {k} differential diagnoses. "
    "Use exactly this format: [DDX] (diagnoses)"
)


# =============================================================================
# UTILITIES
# =============================================================================

def _load_all_cases(patient_db_path: str) -> List[Dict]:
    if patient_db_path.endswith(".json"):
        with open(patient_db_path, encoding="utf-8") as f:
            return json.load(f)
    else:
        cases = []
        with open(patient_db_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cases.append(rec.get("patient_info") or rec)
        return cases


def _load_judge_prompt(prompt_dir: str) -> str:
    path = os.path.normpath(os.path.join(prompt_dir, "..", "eval", "eval_ddx_prompt.txt"))
    if os.path.isfile(path):
        with open(path) as f:
            return f.read()
    logging.warning("[REWARD] Judge prompt not found at %s — correctness defaults to N", path)
    return ""


async def _async_call(client, messages, model, temperature, seed,
                      max_retries=3, max_tokens=DOCTOR_MAX_TOKENS,
                      extra_body: Optional[Dict] = None):
    for attempt in range(max_retries):
        try:
            kwargs = dict(
                model=model, messages=messages, temperature=temperature,
                seed=seed, max_tokens=max_tokens,
            )
            if extra_body:
                kwargs["extra_body"] = extra_body
            return await client.chat.completions.create(**kwargs)
        except Exception as e:
            err = str(e).lower()
            if any(k in err for k in ("context", "length", "maximum context")):
                if len(messages) > 2:
                    messages = [messages[0]] + messages[3:]
                    continue
                else:
                    raise
            if attempt < max_retries - 1:
                await asyncio.sleep(0.5 * (attempt + 1))
                continue
            raise


def _make_seed(base: int, rollout_idx: int, turn: int, role_salt: int = 0) -> int:
    return (base ^ (rollout_idx * 2654435761) ^ (turn * 40503) ^ role_salt) & 0x7FFFFFFF


def _probe_vllm_port(port: str, timeout: float = 2) -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def _discover_vllm_port(preferred: str) -> str:
    preferred = str(preferred)
    if _probe_vllm_port(preferred):
        return preferred
    for port in _VLLM_PORT_CANDIDATES:
        if port != preferred and _probe_vllm_port(port):
            print(f"[REWARD] vLLM reachable on port {port} (not {preferred})", flush=True)
            return port
    return preferred


def _query_model_name(port: str) -> str:
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=5) as r:
            return json.loads(r.read())["data"][0]["id"]
    except Exception as e:
        raise RuntimeError(f"Cannot reach vLLM server on port {port}: {e}")


def _resolve_model_name(port: str, backend: str) -> str:
    if _probe_vllm_port(port):
        return _query_model_name(port)
    return vllm_model_setup(backend)


def _parse_patient_reward(text: str) -> float:
    """Parse LLM response into a [0, 1] patient reward score.

    Each axis is scored 1–5 by the LLM; scores are averaged and divided by 5,
    e.g. seven scores of [4, 3, 4, 4, 3, 4, 4] → mean 3.71 → (3.71 - 1) / 4 ≈ 0.68.
    """
    # Strip <think>...</think> blocks if present
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()

    # Try labelled format: "Feel at ease: 4"
    scores = []
    for axis in _PATIENT_REWARD_AXES:
        m = re.search(rf"{re.escape(axis)}\s*:\s*(10|[0-9])", text, re.IGNORECASE)
        if m:
            scores.append(int(m.group(1)))

    # Fallback: bare numbers one per line (model skipped axis labels)
    if not scores:
        nums = [int(m) for m in re.findall(r"\b([1-9]|10)\b", text)]
        if len(nums) >= len(_PATIENT_REWARD_AXES):
            scores = nums[:len(_PATIENT_REWARD_AXES)]

    if not scores:
        logging.warning("[REWARD] patient_reward parse failed — raw response: %r", text[:300])
        return 0.0
    if len(scores) < len(_PATIENT_REWARD_AXES):
        logging.warning("[REWARD] patient_reward partial parse (%d/%d axes) — raw: %r",
                        len(scores), len(_PATIENT_REWARD_AXES), text[:300])
    return (sum(scores) / len(scores) - 1) / 4  # [1,5] → [0, 1]


def _strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks from model output.

    Handles two cases:
    - Complete block: <think>...</think>content  → returns content
    - Truncated block (max_tokens cut off </think>): <think>...  → returns ""
    """
    if "<think>" not in text:
        return text
    if "</think>" in text:
        return text.split("</think>", 1)[-1].strip()
    # Thinking block was truncated by max_tokens — no actual response
    return ""


def _insert_instruction(base: str, instruction: str) -> str:
    if not instruction.strip():
        return base
    return base + "\n\nADDITIONAL INSTRUCTIONS:\n" + instruction.strip()


# =============================================================================
# PUBLIC API
# =============================================================================

def dialogue(
    instruction: str,
    persona: Optional[Dict] = None,
    *,
    vllm_port: str = "8000",
    judge_port: Optional[str] = None,
    n_rollouts: int = 20,
    pool_size: int = 16,
    save_path: Optional[str] = None,
    config_path: str = _DEFAULT_CONFIG,
    seed: Optional[int] = None,
    temperature: Optional[float] = None,
    disease_filter: Optional[str] = None,
    cases_override: Optional[List[Dict]] = None,
    return_records: bool = False,
    skip_patient_reward: bool = False,
) -> Tuple:
    """
    Generate n_rollouts patient-doctor dialogues over randomly sampled patients
    and return diagnostic accuracy and patient satisfaction reward.

    Each rollout independently samples a random patient from the full database,
    so accuracy reflects performance across diverse cases.

    Args:
        instruction:  Additional instructions appended to the doctor prompt.
                      Pass "" for the unmodified baseline.
        persona:      Patient persona override. If None, loaded from config.
                      Keys: cefr_type, personality_type,
                            recall_level_type, dazed_level_type.
        vllm_port:    Port of the vLLM server (patient + doctor).
        judge_port:   Port of the judge vLLM server. Defaults to vllm_port.
        n_rollouts:   Number of parallel dialogue simulations.
        pool_size:    Max concurrent rollouts (async semaphore).
        save_path:    If set, saves rollout JSONL + summary JSON here.
        config_path:  Path to OmegaConf config YAML.
        seed:         Override yaml base_seed for patient case sampling.
        temperature:  Override patient and doctor generation temperature.

    Returns:
        Tuple of (accuracy, patient_reward), both floats in [0, 1].
        - accuracy:       fraction of rollouts with correct diagnosis.
        - patient_reward: mean patient satisfaction score across rollouts,
                          averaged over 7 axes (feel at ease, listening,
                          assessment, honesty/trust, addressing concerns,
                          confirming understanding, empathy).
    """
    judge_port = judge_port or vllm_port

    # ── Load config (cached per config_path) ─────────────────────────────
    if config_path not in _cfg_cache:
        _cfg_cache[config_path] = OmegaConf.load(config_path)
    yaml_cfg = _cfg_cache[config_path]

    prompt_dir          = yaml_cfg.prompt_dir
    patient_prompt_file = yaml_cfg.data.patient_prompt_file
    doctor_prompt_file  = yaml_cfg.data.doctor_prompt_file
    patient_backend     = yaml_cfg.patient_agent.backend
    doctor_backend      = yaml_cfg.doctor_agent.backend
    patient_temp        = float(yaml_cfg.patient_agent.params.get("temperature", 0.8))
    doctor_temp         = float(yaml_cfg.doctor_agent.params.get("temperature", 0.8))
    max_turns           = int(yaml_cfg.doctor_agent.max_infs)
    top_k               = int(yaml_cfg.doctor_agent.top_k_diagnosis)
    base_seed           = int(yaml_cfg.experiment.random_seed)

    if seed is not None:
        base_seed = seed
    if temperature is not None:
        patient_temp = temperature
        doctor_temp  = temperature

    if persona is None:
        persona = {
            "cefr_type":         yaml_cfg.patient_agent.persona.cefr_type,
            "personality_type":  yaml_cfg.patient_agent.persona.personality_type,
            "recall_level_type": yaml_cfg.patient_agent.persona.recall_level_option,
            "dazed_level_type":  yaml_cfg.patient_agent.persona.dazed_level_option,
        }
    else:
        # Normalise keys from test_generate_example.py pkl format → expected format
        persona = {
            "cefr_type":         persona.get("cefr_type",         persona.get("cefr")),
            "personality_type":  persona.get("personality_type",  persona.get("personality")),
            "recall_level_type": persona.get("recall_level_type", persona.get("memory_recall_level")),
            "dazed_level_type":  persona.get("dazed_level_type",  persona.get("dazed_level")),
        }

    # ── Load all patient cases ────────────────────────────────────────────
    if cases_override is not None:
        cases = cases_override
    else:
        db_path = os.path.join(yaml_cfg.data_dir, f"{yaml_cfg.data.data_file_name}.json")
        cases   = _load_all_cases(db_path)
        if disease_filter:
            cases = [c for c in cases if c.get("diagnosis") == disease_filter]
            if not cases:
                raise ValueError(f"[REWARD] No cases found for disease_filter={disease_filter!r}")
    print(
        f"[REWARD] {len(cases)} cases loaded | Persona: {persona} | Rollouts: {n_rollouts}"
        + (f" | Disease: {disease_filter}" if disease_filter else ""),
        flush=True,
    )

    # ── Load prompts ──────────────────────────────────────────────────────
    judge_prompt    = _load_judge_prompt(prompt_dir)
    doctor_base_txt = file_to_string(os.path.join(prompt_dir, doctor_prompt_file + ".txt"))

    # ── Discover vLLM ports and build clients ─────────────────────────────
    vllm_port  = _discover_vllm_port(vllm_port)
    judge_port = _discover_vllm_port(judge_port) if judge_port != vllm_port else vllm_port

    if not _probe_vllm_port(vllm_port):
        raise RuntimeError(f"Cannot reach vLLM server on port {vllm_port}.")

    vllm_client  = AsyncOpenAI(api_key="EMPTY", base_url=f"http://localhost:{vllm_port}/v1")
    judge_client = (
        AsyncOpenAI(api_key="EMPTY", base_url=f"http://localhost:{judge_port}/v1")
        if judge_port != vllm_port else vllm_client
    )
    patient_model = _resolve_model_name(vllm_port, patient_backend)
    doctor_model  = _resolve_model_name(vllm_port, doctor_backend)
    judge_model   = (
        _resolve_model_name(judge_port, doctor_backend)
        if judge_port != vllm_port else patient_model
    )
    print(f"[REWARD] Models — main: {patient_model!r}  judge: {judge_model!r}", flush=True)

    semaphore = asyncio.Semaphore(pool_size)
    """
    # ── Doctor prompt preview (using first case as example) ──────────────
    _sample = doctor_base_txt.format(
        total_idx=max_turns, curr_idx=0, remain_idx=max_turns,
        top_k_diagnosis=top_k, **copy.deepcopy(cases[0]),
    )
    _sample = _insert_instruction(_sample, instruction)
    print("\n" + "=" * 60)
    print("[REWARD] Doctor prompt (turn 0 preview, case 0):")
    print("=" * 60)
    print(_sample)
    print("=" * 60 + "\n", flush=True)
    """
    # ── Inner async functions ─────────────────────────────────────────────

    async def _run_one(rollout_idx: int) -> Dict:
        async with semaphore:

            # Sample a random patient for this rollout (seeded for reproducibility)
            case = random.Random(base_seed ^ rollout_idx).choice(cases)

            patient_case  = copy.deepcopy(case)
            patient_agent = PatientAgent(
                patient_profile=patient_case,
                backend_str=patient_backend,
                backend_api_type="vllm",
                prompt_dir=prompt_dir,
                prompt_file=patient_prompt_file,
                cefr_type=persona["cefr_type"],
                personality_type=persona["personality_type"],
                recall_level_type=persona["recall_level_type"],
                dazed_level_type=persona["dazed_level_type"],
            )
            patient_system_prompt = patient_agent.system_prompt
            gt_diagnosis          = patient_agent.diagnosis

            doctor_case = copy.deepcopy(case)
            doctor_infs = 0

            def _doctor_sys() -> str:
                fmt = doctor_base_txt.format(
                    total_idx=max_turns,
                    curr_idx=doctor_infs,
                    remain_idx=max_turns - doctor_infs,
                    top_k_diagnosis=top_k,
                    **doctor_case,
                )
                return _insert_instruction(fmt, instruction)

            doctor_msgs: List[Dict] = [
                {"role": "system",    "content": _doctor_sys()},
                {"role": "assistant", "content": DOCTOR_GREET},
            ]
            patient_msgs: List[Dict] = [
                {"role": "system", "content": patient_system_prompt},
                {"role": "user",   "content": DOCTOR_GREET},
            ]
            dialog: List[Dict] = [{"role": "Doctor", "content": DOCTOR_GREET}]

            for turn in range(max_turns):

                # Patient turn
                try:
                    p_resp = await _async_call(
                        vllm_client, patient_msgs, patient_model,
                        temperature=patient_temp,
                        seed=_make_seed(base_seed, rollout_idx, turn),
                        max_tokens=PATIENT_MAX_TOKENS,
                        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                    )
                    p_text = p_resp.choices[0].message.content
                    p_text = _strip_thinking(p_text)
                    p_ans = process_string(p_text)
                except Exception as exc:
                    logging.warning("[REWARD] patient error rollout=%d turn=%d: %s",
                                    rollout_idx, turn, exc)
                    p_ans = "[PATIENT_ERROR]"

                patient_msgs.append({"role": "assistant", "content": p_ans})
                dialog.append({"role": "Patient", "content": p_ans})
                doctor_msgs.append({"role": "user", "content": p_ans})

                # Doctor turn
                doctor_infs += 1
                doctor_msgs[0] = {"role": "system", "content": _doctor_sys()}

                d_msgs = list(doctor_msgs)
                if turn == max_turns - 1:
                    d_msgs[-1] = {**d_msgs[-1],
                                  "content": d_msgs[-1]["content"]
                                             + _FINAL_INSTR_TEMPLATE.format(k=top_k)}

                try:
                    d_resp = await _async_call(
                        vllm_client, d_msgs, doctor_model,
                        temperature=doctor_temp,
                        seed=_make_seed(base_seed, rollout_idx, turn, 0xDEADBEEF),
                        max_tokens=DOCTOR_MAX_TOKENS,
                        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                    )
                    d_text = d_resp.choices[0].message.content
                    d_text = _strip_thinking(d_text)
                    d_ans = d_text
                except Exception as exc:
                    logging.warning("[REWARD] doctor error rollout=%d turn=%d: %s",
                                    rollout_idx, turn, exc)
                    d_ans = "[DOCTOR_ERROR]"

                doctor_msgs.append({"role": "assistant", "content": d_ans})
                dialog.append({"role": "Doctor", "content": d_ans})
                patient_msgs.append({"role": "user", "content": d_ans})

                if turn >= 3 and detect_termination(d_ans):
                    break

            # Extract predicted diagnosis
            last_doctor = next(
                (t["content"] for t in reversed(dialog) if t["role"] == "Doctor"), ""
            )
            if last_doctor:
                ddx_raw = last_doctor.lower().split("[ddx]")[-1].strip().lstrip("( ")
                pred = re.split(r"[)\n]", ddx_raw)[0].strip()
            else:
                pred = ""

            # Judge correctness
            gt = gt_diagnosis
            if gt == "Urinary tract infection":
                gt = "Urinary tract infection group (including pyelonephritis and cystitis)"

            correct = "N"
            if pred and judge_prompt:
                try:
                    j_resp = await _async_call(
                        judge_client,
                        [{"role": "user", "content": judge_prompt.format(ddx=pred, ans=gt)}],
                        judge_model, temperature=0.0,
                        seed=base_seed + rollout_idx,
                        max_retries=3, max_tokens=JUDGE_MAX_TOKENS,
                        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                    )
                    j_text = _strip_thinking(j_resp.choices[0].message.content)
                    m = re.search(r"Answer\s*\[Y/N\]\s*:\s*([YN])\b", j_text, re.IGNORECASE)
                    if m:
                        correct = m.group(1).upper()
                    else:
                        t = j_text.strip().upper()
                        correct = t if t in ("Y", "N") else "N"
                except Exception as exc:
                    logging.warning("[REWARD] judge error rollout=%d: %s", rollout_idx, exc)

            # Patient reward evaluation (7-axis satisfaction score)
            patient_reward_score = 0.0

            if skip_patient_reward:
                pass
            elif judge_prompt:
                dialog_text = "\n".join(
                    f"{t['role']}: {t['content']}" for t in dialog
                )
                try:
                    pr_resp = await _async_call(
                        judge_client,
                        [{"role": "user",
                          "content": _PATIENT_REWARD_PROMPT.format(
                              dialogue=dialog_text,
                              persona_description=_build_persona_description(persona),
                          )}],
                        judge_model, temperature=0.0,
                        seed=base_seed + rollout_idx + 1,
                        max_retries=3, max_tokens=PATIENT_REWARD_MAX_TOKENS,
                    )
                    patient_reward_score = _parse_patient_reward(
                        pr_resp.choices[0].message.content
                    )
                except Exception as exc:
                    logging.warning("[REWARD] patient_reward error rollout=%d: %s",
                                    rollout_idx, exc)
            
            print(
                f"[rollout {rollout_idx:>3}] turns={len(dialog)//2}"
                f"  pred={pred[:60]!r}  gt={gt!r}  correct={correct}"
                f"  patient_reward={patient_reward_score:.3f}",
                flush=True,
            )

            return {
                "case_id": f"{case.get('hadm_id')}:0:{rollout_idx}:{base_seed}",
                "rollout": rollout_idx,
                "persona": persona,
                "dialog":  dialog,
                "reward": {
                    "correct":        correct,
                    "gt_diagnosis":   gt_diagnosis,
                    "pred_diagnosis": pred,
                },
                "patient_reward": patient_reward_score,
            }

    async def _run_all() -> Tuple[float, float, List[Dict]]:
        import time
        t_start = time.time()
        raw = await asyncio.gather(
            *[_run_one(i) for i in range(n_rollouts)],
            return_exceptions=True,
        )
        elapsed = time.time() - t_start

        records: List[Dict] = []
        n_correct = 0
        for i, r in enumerate(raw):
            if isinstance(r, Exception):
                logging.warning("[REWARD] rollout %d raised: %s", i, r)
            else:
                records.append(r)
                if r["reward"]["correct"] == "Y":
                    n_correct += 1

        n_ran    = len(records)
        n_failed = n_rollouts - n_ran
        if n_failed:
            logging.warning("[REWARD] %d/%d rollouts failed — accuracy over %d completed",
                            n_failed, n_rollouts, n_ran)
        accuracy           = n_correct / n_ran if n_ran else 0.0
        avg_patient_reward = (
            sum(r["patient_reward"] for r in records) / n_ran if n_ran else 0.0
        )
        mins, secs = divmod(int(elapsed), 60)
        print(
            f"[REWARD] {n_correct}/{n_ran} correct  →  accuracy = {accuracy:.3f}"
            f"  patient_reward = {avg_patient_reward:.3f}"
            f"  time = {mins}m {secs}s"
            + (f"  ({n_failed} rollouts failed)" if n_failed else ""),
            flush=True,
        )

        if save_path:
            os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            summary = {
                "accuracy":        accuracy,
                "patient_reward":  avg_patient_reward,
                "n_correct":       n_correct,
                "n_rollouts":      n_rollouts,
                "n_cases":         len(cases),
                "persona":         persona,
                "instruction":     instruction,
            }
            summary_path = save_path.replace(".jsonl", "_summary.json")
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            print(f"[REWARD] Saved → {save_path}", flush=True)

        # Explicitly close clients so httpx doesn't try to clean up after the loop closes
        await vllm_client.close()
        if judge_client is not vllm_client:
            await judge_client.close()

        return accuracy, avg_patient_reward, records

    acc, patient_reward, records = asyncio.run(_run_all())
    if return_records:
        return acc, patient_reward, records
    return acc, patient_reward


# =============================================================================
# MAIN
# =============================================================================

def main():
    INSTRUCTION = """
    Prioritize the chief complaint in the first 2 turns.
    Ask only one question per turn. Be concise (1–2 sentences).
    """
    PERSONA = None
    # PERSONA = {
    #     "cefr_type":         "B",
    #     "personality_type":  "distrust",
    #     "recall_level_type": "high",
    #     "dazed_level_type":  "normal",
    # }

    acc, patient_reward = dialogue(
        instruction=INSTRUCTION,
        persona=PERSONA,
        vllm_port=os.environ.get("VLLM_PORT", "8000"),
        judge_port=os.environ.get("JUDGE_PORT", "8000"),
        n_rollouts=20,
        pool_size=16,
        save_path=None,
        config_path=_DEFAULT_CONFIG,
    )
    print(f"\n[RESULT] Accuracy = {acc:.3f}  Patient Reward = {patient_reward:.3f}")


if __name__ == "__main__":
    main()
