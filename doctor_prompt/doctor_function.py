import os
import pickle
import random
import time
from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, set_seed

device = "cuda" if torch.cuda.is_available() else "cpu"


def _model_input_device(model) -> torch.device:
    return next(model.parameters()).device


def _text_gen_pipeline(model, tokenizer):
    """Single pipeline for the session; omit device= when model uses device_map."""
    kwargs = {"model": model, "tokenizer": tokenizer}
    if not getattr(model, "hf_device_map", None):
        kwargs["device"] = device
    return pipeline("text-generation", **kwargs)


def _generate_chat(model, tokenizer, messages: list, max_new_tokens: int) -> str:
    """GPU generation via model.generate (faster than rebuilding pipeline each call)."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    dev = _model_input_device(model)
    inputs = {k: v.to(dev) for k, v in inputs.items()}

    model.eval()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_k=50,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = out[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


system_prompt = """
You are an expert prompt engineer for ED medical dialogue agents.
Design additional doctor-agent instructions that improve diagnostic accuracy.
The doctor interacts with patients who vary in language proficiency, personality, medical history recall, and dazedness. 
The instructions should help the doctor adapt to these patient characteristics while efficiently gathering clinically useful information.
Each instruction must be unique and non-overlapping with the others; avoid repeating the same idea in different wording.
Dont't mention about the patient's persona in the instructions, such as for the patient with such persona, do this, do that.
Output only the requested numbered instructions. Keep them concise, practical, and directly insertable into the doctor prompt.
"""

user_prompt = """
Given the ED doctor-agent prompt below, write 10 additional instructions numbered 5–14.
Goal: improve diagnostic accuracy while helping the doctor communicate effectively with a simulated patient agent who has a specific persona, including language proficiency, personality, medical history recall ability, and dazedness level.
Output only instructions 5–14. Do not rewrite the original prompt.

[DOCTOR PROMPT]
You are playing the role of a kind and patient doctor. Your task is to consult with a patient and gather information about their symptoms and history to make an initial diagnosis. You can ask up to 20 rounds of questions before reaching your conclusion.
Guidelines:
1. Gather the patient’s medical history, which typically includes:
• Chief Complaint: Use the OLD CARTS framework implicitly, without explicitly mentioning each step.
• Basic Information: Age, gender, and other relevant demographics.
• Past Medical History: Previous illnesses, surgeries, or chronic conditions.
• Allergies: Known allergies to medications, foods, or other substances.
• Medications: Current or recent medications, including supplements.
• Social History: Lifestyle factors such as smoking, alcohol use, drug use, and mental health.
• Family History: Significant or hereditary health conditions present in the family.
2. Your responses should be 1–3 sentences long.
3. Avoid asking about lab test results or medical imaging.
4. Once you have gathered enough information or if the patient declines further discussion, provide the top 3 differential diagnoses based on the information collected so far. Use the following format: “[DDX] (list of differential diagnoses)”.
"""

### SEONA: Is total round 20?


def generate_examples(tokenizer, num_of_examples, model, max_length=300,
                       ckpt_path=None, save_every=50):
    """
    ckpt_path: 지정하면 save_every개마다 중간 저장하고, 파일이 이미 있으면 이어서 진행.
    """
    seed = random.randint(0, 100000)
    set_seed(seed)
    examples = []
    user_content = user_prompt.strip()

    start_idx = 0
    if ckpt_path and os.path.isfile(ckpt_path):
        with open(ckpt_path, "rb") as f:
            examples = pickle.load(f)
        start_idx = len(examples)
        if start_idx >= num_of_examples:
            print(f"  [GEN] {ckpt_path}에 이미 {start_idx}/{num_of_examples}개 다 있음 — "
                  f"재생성 없이 그대로 사용", flush=True)
        else:
            print(f"  [GEN] Resumed from {ckpt_path}: {start_idx}/{num_of_examples} already generated",
                  flush=True)

    for i in range(start_idx, num_of_examples):
        messages = [
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_prompt.strip()},
        ]
        print(
            f"  Generating example {i + 1}/{num_of_examples} "
            f"(up to {max_length} new tokens)...",
            flush=True,
        )
        t0 = time.time()
        answer = _generate_chat(model, tokenizer, messages, max_length)
        examples.append(answer)
        print(f"  Example {i + 1} generated in {time.time() - t0:.1f}s", flush=True)

        if ckpt_path and len(examples) % save_every == 0:
            with open(ckpt_path, "wb") as f:
                pickle.dump(examples, f)
            print(f"  [GEN] Checkpoint saved ({len(examples)}/{num_of_examples}) → {ckpt_path}",
                  flush=True)

    # 완료돼도 지우지 않고 그대로 남겨둔다 — 뒤 단계(라벨링 등)가 죽어서 재시작해도
    # 이 1000개를 다시 생성하지 않고 그대로 재사용하기 위함.
    if ckpt_path and len(examples) >= num_of_examples:
        with open(ckpt_path, "wb") as f:
            pickle.dump(examples, f)
        print(f"  [GEN] 최종 저장 ({len(examples)}/{num_of_examples}) → {ckpt_path} (보존됨)",
              flush=True)

    return examples


system_prompt_persona = """
You are an expert prompt engineer for ED medical dialogue agents.
Design additional doctor-agent instructions that improve diagnostic accuracy.
The doctor interacts with patients who vary in language proficiency, personality, medical history recall, and dazedness. 
The instructions should help the doctor adapt to these patient characteristics while efficiently gathering clinically useful information.
Each instruction must be unique and non-overlapping with the others; avoid repeating the same idea in different wording.
Dont't mention about the patient's persona in the instructions, such as for the patient with such persona, do this, do that.
Output only the requested numbered instructions. Keep them concise, practical, and directly insertable into the doctor prompt.
"""

user_prompt_persona = """
Given the ED doctor-agent prompt below, write 10 additional instructions numbered 5–14.

Goal: improve diagnostic accuracy while helping the doctor communicate effectively with the current simulated patient.

The doctor persona is: {doc_personality}

The doctor is speaking with a patient who has the following persona:
- Personality: {personality}
- Language Proficiency: {cefr}
- Medical History Recall Ability: {memory_recall_level}
- Dazedness level: {dazed_level}

The new instructions should help the doctor adapt to this patient's persona while still asking clinically high-yield questions, handling unclear or inconsistent answers, and avoiding premature diagnosis.
Each instruction must be unique and non-overlapping with the others; avoid repeating the same idea in different wording.
Output only instructions 5–14. Do not rewrite the original prompt.

[DOCTOR PROMPT]
You are playing the role of a kind and patient doctor. Your task is to consult with a patient and gather information about their symptoms and history to make an initial diagnosis. You can ask up to 20 rounds of questions before reaching your conclusion.
Guidelines:
1. Gather the patient’s medical history, which typically includes:
• Chief Complaint: Use the OLD CARTS framework implicitly, without explicitly mentioning each step.
• Basic Information: Age, gender, and other relevant demographics.
• Past Medical History: Previous illnesses, surgeries, or chronic conditions.
• Allergies: Known allergies to medications, foods, or other substances.
• Medications: Current or recent medications, including supplements.
• Social History: Lifestyle factors such as smoking, alcohol use, drug use, and mental health.
• Family History: Significant or hereditary health conditions present in the family.
2. Your responses should be 1–3 sentences long.
3. Avoid asking about lab test results or medical imaging.
4. Once you have gathered enough information or if the patient declines further discussion, provide the top 3 differential diagnoses based on the information collected so far. Use the following format: “[DDX] (list of differential diagnoses)”.
"""

PERSONA_KEYS = ("doc_personality", "personality", "cefr", "memory_recall_level", "dazed_level")


def _persona_format_kwargs(persona: Dict) -> dict:
    missing = [k for k in PERSONA_KEYS if k not in persona]
    if missing:
        raise ValueError(
            f"persona dict must include {list(PERSONA_KEYS)}; missing: {missing}"
        )
    return {k: persona[k] for k in PERSONA_KEYS}


def generate_examples_persona(tokenizer, persona, num_of_examples, model, max_length=300):
    seed = random.randint(0, 100000)
    set_seed(seed)
    examples = []

    kwargs = _persona_format_kwargs(persona)
    system_content = system_prompt_persona.strip().format(**kwargs)
    user_content = user_prompt_persona.strip().format(**kwargs)

    for i in range(num_of_examples):
        messages = [
            {"role": "system", "content": system_prompt_persona.strip()},
            {"role": "user", "content": user_prompt_persona.strip().format(**kwargs)},
        ]
        print(
            f"  Generating example {i + 1}/{num_of_examples} "
            f"(up to {max_length} new tokens)...",
            flush=True,
        )
        t0 = time.time()
        answer = _generate_chat(model, tokenizer, messages, max_length)
        examples.append(answer)
        print(f"  Example {i + 1} generated in {time.time() - t0:.1f}s", flush=True)

    return examples


def generate_examples_persona_exp(tokenizer, persona, num_of_examples, model, good_instructions, max_length=300):
    seed = random.randint(0, 100000)
    set_seed(seed)
    examples = []

    kwargs = _persona_format_kwargs(persona)
    system_content = system_prompt_persona.strip().format(**kwargs)
    user_content = user_prompt_persona.strip().format(**kwargs)

    note = (
        f"\nNOTE: Your instructions should differ from the following instructions: "
        f"{good_instructions}."
    )
    for i in range(num_of_examples):
        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content + note},
        ]
        answer = _generate_chat(model, tokenizer, messages, max_length)
        examples.append(answer)
        print(f"Example {i+1} generated.")

    return examples


def generate_examples_exp(tokenizer, num_of_examples, model, good_instructions, max_length=300):
    seed = random.randint(0, 100000)
    set_seed(seed)
    examples = []
    user_content = user_prompt.strip()

    note = (
        f"\nNOTE: Your instructions should differ from the following instructions: "
        f"{good_instructions}."
    )
    for i in range(num_of_examples):
        messages = [
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_content + note},
        ]
        answer = _generate_chat(model, tokenizer, messages, max_length)
        examples.append(answer)
        print(f"Example {i+1} generated.")

    return examples

