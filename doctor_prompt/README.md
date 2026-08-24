# DoctorAgent — doctor_prompt 실행 가이드

의사(doctor) 역할의 LLM이 persona가 다른 가상 환자와 대화하며 진단하도록,
오프라인 RL(ILQL, `trlx`)로 instruction을 학습시키는 파이프라인입니다.
이 문서는 `/mnt/DoctorAgent/doctor_prompt`를 처음 다루는 사람을 위한 실행 가이드입니다.

> 이 디렉토리에는 `.git`이 있지만 완전히 무관한 다른 프로젝트(GoodLiar)의 레포입니다.
> doctor_prompt 관련 변경 이력은 git으로 추적되지 않으니, 코드를 고치기 전에
> 실행 중인 다른 사람의 실험(체크포인트·결과 파일)을 덮어쓰지 않도록 각별히 주의하세요.

---

## 1. 전체 구조 한눈에 보기

```
1) vLLM 서버 기동          run_vllm_all.sh
        │  (가상 환자 시뮬레이션 + 의사 모델 추론용 OpenAI-호환 서버)
        ▼
2) instruction 라벨링       label_170_persona2.py   (persona별로 미리 한 번만 해두면 됨)
        │  (170명 환자 풀에 instruction들을 굴려서 accuracy를 매김 → 오프라인 RL reward)
        ▼
3) RL 학습                  main.py <persona_idx> <gpu_id>
        (epoch 0: 라벨링된 데이터로 초벌 학습 → epoch 1~5: 생성→평가→학습 반복)
```

핵심 스크립트 4개:

| 파일 | 역할 |
|---|---|
| `run_vllm_all.sh` | 가상 환자/의사 추론용 vLLM 서버(들)를 GPU에 띄움 |
| `label_170_persona2.py` | persona 하나 고정해서 15,850개 instruction을 170명 환자 풀에 굴려 accuracy 라벨링 |
| `main.py` | **실제로 쓰는 학습 스크립트.** persona 선택 → epoch 0~5 오프라인 RL 학습 |
| `main_v2.py` | 별도 실험용 스크립트. 저장 경로에 persona/RUN_TAG 태그가 없어 **지금까지의 실제 결과물은 전부 main.py가 만든 것**. 용도가 불분명하니 지금은 `main.py`만 사용하세요. |

---

## 2. 사전 준비

### 2.1 conda 환경

```bash
conda activate doctor_prompt
```

`run_vllm_all.sh`는 `PYTHON="python"`(경로 하드코딩 아님)을 쓰므로 **반드시 먼저 `conda activate doctor_prompt`를 해야** 올바른 vLLM이 실행됩니다. 안 하면 base 환경 python이 잡혀서 `vllm` 모듈이 없다고 에러 납니다.

`main.py`, `label_170_persona2.py`는 직접 인터프리터 경로를 지정해서 실행해도 됩니다:
```
/home/seona/miniconda3/envs/doctor_prompt/bin/python
```

### 2.2 모델 / HF 캐시

- 모델: `meta-llama/Llama-3.1-8B-Instruct`
- HF 캐시 위치: `hf_paths.py`가 자동으로 `/mnt/.cache/huggingface`를 `HF_HOME`으로 잡고 심볼릭 링크까지 설정해줍니다. 스크립트 맨 위에서 `setup_hf_cache()`를 호출하므로 따로 신경 쓸 필요는 없습니다.

### 2.3 입력 데이터 존재 확인

| 파일 | 용도 |
|---|---|
| `patient_profile_original.json` (doctor_prompt 루트) | 실제 환자 풀 (170명). `main.py`에서는 변수명이 `PATIENTS_5_PATH`이지만 **실제로는 170명 전체**를 로드합니다 (이름에 낚이지 마세요) |
| `results/instruction_initial_label.pkl` 또는 `test_outputs/instruction_initial.pkl` | 라벨링 전 원본 instruction 풀 |
| `results/label_170_persona2.pkl` | persona 2로 미리 라벨링해둔 결과. `main.py <persona번호>`가 epoch 0 시작 시 그 번호에 대응하는 라벨 파일을 자동으로 찾아 읽습니다 (5절 참고) |

### 2.4 GPU 확인 (공유 서버)

```bash
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
```

`run_vllm_all.sh`는 기본으로 **GPU 4, 5, 6**을 쓰도록 되어 있습니다. 다른 사람이 이미 그 GPU를 쓰고 있으면 스크립트 안의 `GPUS=(4 5 6)`, `GPU_PORT` 배열과 `main.py`의 `CUDA_VISIBLE_DEVICES`(학습용 GPU)를 비어있는 번호로 바꿔서 맞춰야 합니다. 예약 시스템이 없는 서버라 겹치면 서로의 프로세스가 죽습니다.

---

## 3. Step 1 — vLLM 서버 기동

```bash
cd /mnt/DoctorAgent/doctor_prompt
conda activate doctor_prompt
bash run_vllm_all.sh
```

- GPU 4/5/6에 각각 vLLM API 서버를 띄우고 포트 **8000/8001/8002**로 응답합니다 (이 포트 번호는 `main.py`의 `EVAL_PORTS`와 반드시 일치해야 합니다).
- 이 서버들에는 이 GPU 세대(Blackwell, sm_120)에서 `flashinfer`가 시스템 nvcc(구버전)를 오인식하는 문제를 우회하기 위한 `CUDA_HOME`/`LD_PRELOAD` 설정이 포함돼 있습니다. 굳이 손댈 필요 없습니다.
- **워치독/자동 재시작 없음.** 서버가 죽으면 그냥 죽은 채로 남습니다 — 의도된 동작입니다(과거 워치독이 재시작 폭주를 일으킨 적이 있어 제거됨). 죽었으면 스크립트를 다시 실행하세요.
- 준비 여부 확인:
  ```bash
  for p in 8000 8001 8002; do curl -sf -m 3 "http://localhost:$p/v1/models" > /dev/null && echo "$p OK" || echo "$p DOWN"; done
  ```
- 완전히 끄려면:
  ```bash
  kill $(cat /tmp/run_vllm_all.pid)
  # 또는
  pkill -f "vllm.entrypoints.openai.api_server"
  ```

---

## 4. Step 2 — Instruction 라벨링

> **현재 완결된 persona 라벨링 데이터는 2개입니다.** 나머지 persona(1, 3~9)는 아래 명령어로
> 직접 라벨링해야 `main.py <그 번호>`가 제대로 동작합니다(5절 참고 — `main.py`가 persona
> 번호로 파일을 자동으로 찾습니다).
>
> **두 파일은 라벨링 방식(환자 케이스 수·샘플링 횟수)이 서로 다르니, 쓰기 전에 꼭 확인하세요:**
>
> | 파일 | persona | 환자 케이스 | 샘플링 | accuracy 해상도(실측) |
> |---|---|---|---|---|
> | `results/label_170_persona2.pkl` | 2 (impatient/low) | 170명 풀에서 매번 랜덤 샘플 | instruction당 10 rollout | 0.1 단위 (0.1~1.0, 10개 값) |
> | `results/label_per_patient_reward.pkl` | 0 (distrust/high) | **고정 5명**, 랜덤 샘플 아님 | instruction당 5명 각 1회 | 0.2 단위 (0.0~1.0, 6개 값뿐) |
>
> `label_per_patient_reward.pkl`은 170명 풀이 아니라 **환자 5명만 고정으로 써서 1회씩만** 평가한
> 훨씬 거친(coarse) 라벨입니다 — accuracy 값이 0, 0.2, 0.4, 0.6, 0.8, 1.0 여섯 가지밖에 없다는
> 걸로 실제 확인했습니다(반면 persona2는 0.1 단위로 10가지). 두 파일을 같은 기준으로 비교하거나
> 섞어서 쓰면 안 됩니다.

`results/label_170_persona2.pkl`이 이미 있으면 **이 단계는 건너뛰어도 됩니다** (`main.py`가 자동으로 이 파일을 재사용합니다). 새 persona로 처음부터 라벨링하고 싶을 때만 실행하세요.

**persona 2(기존과 동일)**:
```bash
cd /mnt/DoctorAgent/doctor_prompt
python label_170_persona2.py \
    --pkl results/instruction_initial_label.pkl \
    --patient_db /mnt/DoctorAgent/PatientSim/src/data/final_data/patient_profile_original.json \
    --vllm_ports 8000 8001 8002 \
    --workers 32 \
    --n_rollouts 10
```

**다른 persona로 새로 라벨링** — `--persona <0~9>`만 추가하면 됩니다(예: 6번):
```bash
cd /mnt/DoctorAgent/doctor_prompt
python label_170_persona2.py \
    --persona 6 \
    --pkl results/instruction_initial_label.pkl \
    --patient_db /mnt/DoctorAgent/PatientSim/src/data/final_data/patient_profile_original.json \
    --vllm_ports 8000 8001 8002 \
    --workers 32 \
    --n_rollouts 10
```
`--out`을 안 주면 `results/label_170_persona<번호>.json`/`.pkl`로 자동 저장되고, pkl 안의
`persona` 값도 그 번호에 해당하는 `PERSONA_KEYS` 값으로 정확히 채워집니다 — `main.py <그 번호>`를
실행하면 이 파일을 바로 찾아서 씁니다(5절 참고).

**주의**: 스크립트 기본값(`--pkl`, `--patient_db`)이 존재하지 않는 옛 경로로 되어 있어서, 위처럼 **`--pkl`, `--patient_db`, `--vllm_ports`를 매번 명시**해야 합니다.

- 15,850개 instruction × `n_rollouts`(기본 10)회를, 170명 환자 풀에서 랜덤 샘플링해 굴리고 accuracy를 계산합니다.
- 대화 전문은 `<out 파일명>_dialogs/`에 instruction별 JSONL로 저장됩니다.
- `--save_every`(기본 100)마다 체크포인트(`*.ckpt.json`) 저장 → 죽어도 이어서 진행됩니다.
- 결과는 `.json`(사람이 보기용)과 `.pkl`(main.py가 읽는 용도) 둘 다 저장됩니다.

---

## 5. Step 3 — RL 학습 (`main.py`)

```bash
cd /mnt/DoctorAgent/doctor_prompt
CUDA_VISIBLE_DEVICES=<학습에 쓸 GPU 번호> python main.py <persona_idx>
```

예 (persona 2, GPU 3 사용):
```bash
CUDA_VISIBLE_DEVICES=3 python main.py 2
```

vLLM 서버(Step 1)가 8000/8001/8002에 떠 있어야 하고, 학습에 쓰는 GPU는 vLLM이 쓰는 GPU(4/5/6)와 겹치지 않게 고르세요.

> **epoch 0의 초기 라벨 파일은 persona 번호로 자동으로 찾습니다** (`main.py`의
> `_LABEL_PATH_BY_PERSONA`, epoch 0 블록 시작 부분):
> ```python
> _LABEL_PATH_BY_PERSONA = {
>     "0": "./results/label_per_patient_reward.pkl",
> }
> label_path = _LABEL_PATH_BY_PERSONA.get(arg1, f"./results/label_170_persona{arg1}.pkl")
> ```
> 즉 `main.py 0` → `label_per_patient_reward.pkl`(예외 매핑), `main.py 2` → `label_170_persona2.pkl`,
> `main.py 6` → `label_170_persona6.pkl`(관례상 이름) 이런 식으로 **명령어만 바꾸면 자동으로 대응되는
> 파일을 찾습니다.** 단, 그 persona의 라벨링 파일이 아직 없으면(1, 3~9 등) 4절 명령어로 먼저
> 라벨링부터 해야 합니다 — 없는 상태로 그냥 돌리면 `main.py`가 자체적으로 5명 고정 환자 방식
> (`label_instructions_5patients`)으로 새로 라벨링을 시작합니다(4절 표의 "거친" 방식과 동일한
> 샘플링이니, 170명 풀 기준의 정교한 라벨을 원하면 4절 명령어로 미리 만들어두세요).
> persona 0(`label_per_patient_reward.pkl`)은 4절 표에서 봤듯 **환자 5명 고정, 1회씩만** 라벨링된
> 거친 데이터라는 점을 감안하고 결과를 해석하세요.

### 5.1 CLI 옵션

| 인자 | 설명 |
|---|---|
| 1번째 위치 인자 | persona 번호 (`0`~`9`, 아래 표). 생략 시 `0` |
| 2번째 위치 인자 | GPU 번호. `CUDA_VISIBLE_DEVICES`가 이미 env로 설정돼 있으면 무시됨 |
| `--smoke-test` | 실제 학습 없이 결과 디렉토리 쓰기 권한만 확인하고 종료 |
| `--label-only` | epoch 0용 초기 라벨링만 하고 학습 없이 종료 |

### 5.2 Persona 번호 (`PERSONA_KEYS`)

| # | personality | recall | cefr | dazed |
|---|---|---|---|---|
| 0 | distrust | high | A | normal |
| 1 | plain | high | A | normal |
| 2 | impatient | low | A | normal |
| 3 | plain | high | A | high |
| 4 | verbose | high | A | normal |
| 5 | pleasing | high | A | normal |
| 6 | overanxious | high | A | normal |
| 7 | verbose | high | A | normal |
| 8 | plain | high | C | normal |
| 9 | plain | low | A | normal |

### 5.3 epoch 구조 (`for epoch in range(6)`)

- **epoch 0** — "warmup": `label_170_persona2.pkl`의 기존 라벨(reward)로 오프라인 RL 학습.
  - 5번의 **inner epoch**(warm-restart 학습 라운드, `NUM_INNER_EPOCHS = 5`)를 돌며, 매 inner epoch마다 학습 → 새 instruction 생성 → 170명 중 10명(`sample_size=10`) 샘플에 평가.
  - 5번 중 **eval accuracy가 가장 좋았던 inner epoch의 체크포인트**를 최종 `TEMP_CKPT`로 승격시켜 epoch 1로 넘깁니다(단순 마지막 라운드가 아님).
  - 중간에 죽어도 `results/epoch0_inner_log_<persona>_<RUN_TAG>.json`을 보고 이미 끝난 inner epoch는 건너뛰고 이어갑니다.
- **epoch 1~5** — 매 epoch마다: 직전 체크포인트로 instruction 생성 → 170명 중 10명 샘플 평가 → reward로 재학습 → best 모델이면 저장.

전체 6개 epoch가 자동으로 순차 실행됩니다(중간에 멈추는 코드 없음). 로그는 `results/epoch_acc_persona<persona>_<RUN_TAG>.json`에 epoch마다 누적 저장되고, 재실행 시 이미 끝난 epoch/inner epoch는 자동으로 스킵됩니다.

### 5.4 `RUN_TAG` — 새 실험을 시작하려면

`main.py` 안에 `RUN_TAG = "0812"`처럼 **날짜 문자열이 하드코딩**되어 있습니다. 이 태그가 모든 산출물 파일명(`epoch_acc_persona*_<RUN_TAG>.json`, `temp_inner_ckpt_panda_*_<RUN_TAG>`, `ckpts_trlx_epoch0_*_<RUN_TAG>_inner*` 등)에 그대로 들어갑니다.

- **같은 RUN_TAG로 재실행** → 이전에 완료된 epoch/inner epoch는 스킵하고 이어서 진행 (resume).
- **완전히 새로 처음부터 돌리고 싶다** → `main.py` 상단의 `RUN_TAG` 값을 새 문자열로 바꾸세요. 안 바꾸면 기존 산출물과 충돌하거나 그걸 그대로 재사용합니다.
- persona별 경로는 `{arg1}`이 같이 들어가 있어서 **서로 다른 persona끼리는 안전하게 격리**되어 있습니다 (한 persona의 체크포인트가 다른 persona 걸 덮어쓰지 않음).

---

## 6. 결과물 확인

```bash
cat results/epoch_acc_persona<persona번호>_<RUN_TAG>.json
```

각 epoch의 `mean_acc`와 환자(질환)별 breakdown(`per_patient`)이 들어있습니다. 같은 이름의 `.png`로 그래프도 저장됩니다.

학습된 모델 체크포인트: `temp_inner_ckpt_panda_<persona>_<RUN_TAG>/` (epoch 0 종료 시점 기준 최선 모델). best 모델은 `ckpts_panda_doctor_case_<acc>_<persona dict>_<RUN_TAG>/`에도 별도 저장됩니다.

wandb에도 `eval/*` 지표가 실시간으로 올라갑니다.

---

## 7. 알려진 이슈 / 주의사항

1. **`label_170_persona2.py`의 `--pkl`/`--patient_db` 기본값이 실제 파일 위치와 다릅니다.** 항상 명시하세요(4절 참고). `--persona`로 다른 persona도 라벨링 가능합니다(기본값 2).
2. **pkl 파일 안의 persona 값이 진짜 근거입니다.** 파일명(`label_170_personaN.pkl`)만 보고 믿지 말고, 실제로 열어서 `d["persona"]`를 확인하세요:
   ```bash
   python -c "import pickle; d=pickle.load(open('results/label_170_persona2.pkl','rb')); print(d['persona'])"
   ```
3. **vLLM 서버는 자동 재시작되지 않습니다.** `main.py` 실행 중 8000/8001/8002 커넥션 에러가 나면, 먼저 vLLM 프로세스가 살아있는지/GPU가 다른 사람 작업으로 꽉 찼는지 확인하고 `run_vllm_all.sh`를 다시 실행하세요.
