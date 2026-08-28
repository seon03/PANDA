# DoctorAgent — doctor_prompt 실행 가이드

의사(doctor) 역할의 LLM이 persona가 다른 가상 환자와 대화하며 진단하도록,
오프라인 RL(ILQL, `trlx`)로 instruction을 학습시키는 파이프라인입니다.

---

## 0. Quick Start (이 순서로 돌아가는 것 확인됨 — 2026-08-28)

`data/patient_profile_original.json`, `data/label_170_persona2.pkl`이 이미 준비돼 있고,
PatientSim이 `/mnt/DoctorAgent/PatientSim`에 있다는 가정하의 최소 명령어입니다. 각 단계
자세한 설명/문제 생겼을 때 대처법은 아래 1절부터 참고하세요.

```bash
# 0) conda 환경 — 이미 로컬에 doctor_prompt 환경이 있으면 이 한 줄이면 됨
conda activate doctor_prompt
# 없으면(예: "EnvironmentNameNotFound" 에러) 먼저 심볼릭 링크로 가져온 뒤 위 줄 실행 (2.1절 참고):
#   ln -s /mnt/DoctorAgent/miniconda3/envs/doctor_prompt ~/miniconda3/envs/doctor_prompt

# 1) PatientSim 심볼릭 링크 (최초 1회만)
ln -s /mnt/DoctorAgent/PatientSim /mnt/DoctorAgent/doctor_prompt/PANDA/PatientSim

# 2) vLLM 서버 3개 기동 (GPU 1/2/3, 포트 8000/8001/8002)
cd /mnt/DoctorAgent/doctor_prompt/PANDA/doctor_prompt
bash run_vllm_all.sh
```

다른 터미널에서 준비됐는지 확인:
```bash
for p in 8000 8001 8002; do curl -sf -m 3 "http://localhost:$p/v1/models" > /dev/null && echo "$p OK" || echo "$p DOWN"; done
```

3개 다 `OK`면 학습 시작 (vLLM이 안 쓰는 GPU로, 예: GPU 0):
```bash
cd /mnt/DoctorAgent/doctor_prompt/PANDA/doctor_prompt
CUDA_VISIBLE_DEVICES=0 python main.py 2
```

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

### 파일 구성

| 파일/폴더 | 역할 |
|---|---|
| `run_vllm_all.sh` | 가상 환자/의사 추론용 vLLM 서버 3개를 GPU에 띄움 (실행 진입점) |
| `label_170_persona2.py` | persona 하나 골라서 15,850개 instruction을 170명 환자 풀에 굴려 accuracy 라벨링 (실행 진입점) |
| `main.py` | **학습 스크립트.** persona 선택 → epoch 0~5 오프라인 RL 학습 (실행 진입점) |
| `hf_paths.py` | HuggingFace 캐시(`HF_HOME`) 경로를 자동으로 잡아주는 유틸. `main.py`/`main.py`가 시작할 때 자동으로 호출함 |
| `doctor_function.py` | `main.py`가 쓰는 의사-모델 관련 헬퍼 함수 모음 (직접 실행 대상 아님, import돼서 쓰임) |
| `run_rollout_reward.py` | 환자-의사 대화를 실제로 시뮬레이션하고 정확도를 채점하는 핵심 로직(`dialogue()`). `main.py`/`label_170_persona2.py` 둘 다 이 모듈에 의존 (직접 실행 대상 아님) |
| `tools/` | 보조 분석/시각화 스크립트 모음 (`eval_*`, `analyze_*`, `plot_*`, `test_*`). 핵심 파이프라인엔 안 쓰이고, 결과 분석·디버깅용 |
| `data/` | 학습에 필요한 데이터. 일부는 저장소에 포함, 일부는 직접 준비해야 함 — 3.3절 참고 |
| `ds_zero2.json` | DeepSpeed ZeRO Stage-2 설정 (trlx/accelerate 학습 시 참고용) |

---

## 2. 사전 준비

### 2.1 conda 환경

이미 `doctor_prompt` conda 환경이 있다면:
```bash
conda activate doctor_prompt
```

**environment.yml로 새로 만드는 건 권장하지 않습니다** — 실제로 시도해봤을 때 그대로 재현이 안 됐습니다 (패키지 버전/빌드 충돌로 추정, 원인 미해결). 그래서 이 저장소엔 environment yaml을 아예 포함하지 않았습니다.

대신, **이미 만들어져 있는 환경을 심볼릭 링크로 가져와 쓰는 방법**이 실제로 동작했습니다. 같은 서버/스토리지에 미리 구성된 `doctor_prompt` 환경이 있다면:
```bash
ln -s /mnt/DoctorAgent/miniconda3/envs/doctor_prompt ~/miniconda3/envs/doctor_prompt
conda activate doctor_prompt
```
(대상 경로는 각자의 miniconda3 설치 위치에 맞게 바꾸세요. 다른 서버/컴퓨터에서 새로 시작하는 경우에는 이 방법을 쓸 수 없으니, `pip freeze`/`conda list` 등으로 기존 환경의 패키지 목록을 직접 뽑아서 새로 구성해야 합니다 — 이 저장소엔 그 목록이 없습니다.)

`run_vllm_all.sh`는 `PYTHON="python"`(경로 하드코딩 아님)을 쓰므로 **반드시 먼저 `conda activate doctor_prompt`를 해야** 올바른 vLLM이 실행됩니다.

### 2.2 모델 / HF 캐시

- 모델: `meta-llama/Llama-3.1-8B-Instruct` (HuggingFace에서 접근 권한 필요)
- HF 캐시 위치: `hf_paths.py`가 자동으로 `HF_HOME`을 잡아줍니다 (기본값 `/mnt/.cache/huggingface` — 서버 환경에 맞게 `hf_paths.py`의 `DEFAULT_HF_HOME`을 조정하거나 `HF_HOME` 환경변수로 덮어쓰세요).

### 2.3 데이터 준비 (`data/`)

| 파일 | 저장소에 포함? | 설명 |
|---|---|---|
| `data/instruction_initial_label.pkl` | ✅ 포함 | 원본 instruction 풀(15,850개) + persona 다양성 조합. 순수 텍스트 instruction + 성능 점수만 있고 환자 식별정보 없음 |
| `data/instruction_initial.pkl` | ✅ 포함 | 위와 유사한 또 다른 원본 instruction 풀(15,860개). `main.py`가 epoch 0에서 라벨 파일이 없을 때 이걸 씀 |
| `data/patient_profile_original.json` | ❌ **직접 준비 필요** | 환자 170명 프로필(hadm_id, 인구통계, 병력 등). **MIMIC-III/IV(PhysioNet) 파생 데이터라 재배포 금지** — PhysioNet에서 본인 credentialed access로 직접 받은 뒤, 이 저장소의 데이터 스키마에 맞게 변환해서 `data/patient_profile_original.json`에 넣으세요 |
| `data/label_170_persona<N>.pkl` | ❌ **직접 생성 필요** | persona N으로 라벨링한 결과 (4절 명령어로 생성). 환자 hadm_id+진단명이 rollout마다 그대로 들어있어 **역시 재배포 금지** 대상입니다. 없어도 되지만, 있으면 `main.py`가 epoch 0 라벨링을 건너뛰고 바로 학습을 시작합니다 |

**`patient_profile_original.json` 없이는 아무것도 못 돌립니다** — `label_170_persona2.py`(`--patient_db`)와 `main.py`(`PATIENTS_5_PATH`) 둘 다 필수로 요구합니다. 이 파일을 준비하는 방법(전처리 스크립트 등)은 별도 PatientSim 저장소 쪽을 참고하세요(2.4절).

### 2.4 외부 저장소 의존성 (PatientSim)

`run_rollout_reward.py`가 이 저장소와 **같은 부모 디렉토리에 나란히 있는 `../PatientSim/src`**를 `sys.path`에 추가해서 `PatientAgent`, prompt 템플릿 등을 가져옵니다. 즉 디렉토리 구조가 이래야 합니다:

```
<부모 폴더>/
├── doctor_prompt/     (이 저장소)
└── PatientSim/        (별도로 clone)
```

`PatientSim`이 없으면 `main.py`/`label_170_persona2.py` 둘 다 import 단계에서 바로 실패합니다
(`ModuleNotFoundError: No module named 'agent'` 같은 에러가 남).

이미 PatientSim을 다른 위치(예: 이 서버의 `/mnt/DoctorAgent/PatientSim`)에 clone해뒀다면, 굳이 다시
clone하지 말고 **심볼릭 링크(symlink, 바로가기)**로 연결하면 됩니다 — `<부모 폴더>` 자리에 실제
PatientSim 폴더를 가리키는 바로가기만 만들어주면 됩니다:

```bash
ln -s /mnt/DoctorAgent/PatientSim <부모 폴더>/PatientSim
```

예를 들어 이 저장소를 `/mnt/DoctorAgent/doctor_prompt/PANDA/doctor_prompt`에 두고 실행한다면:
```bash
ln -s /mnt/DoctorAgent/PatientSim /mnt/DoctorAgent/doctor_prompt/PANDA/PatientSim
```

### 2.5 GPU 확인 (공유 서버라면)

```bash
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
```

`run_vllm_all.sh`는 기본으로 **GPU 1, 2, 3**을 쓰도록 되어 있습니다. 다른 프로세스가 이미 그 GPU를 쓰고 있으면 스크립트 안의 `GPUS=(1 2 3)`, `GPU_PORT` 배열과 `main.py` 실행 시 넘기는 `CUDA_VISIBLE_DEVICES`(학습용 GPU)를 비어있는 번호로 바꿔서 맞추세요. 공유 서버에서 예약 시스템 없이 겹치면 서로의 프로세스가 죽습니다.

### 2.6 GPU 번호를 바꾸고 싶다면

vLLM용 GPU와 학습용 GPU, 총 두 군데를 각각 고쳐야 합니다.

**1) vLLM 서버 GPU — `run_vllm_all.sh` 안의 두 줄을 수정**
```bash
GPUS=(1 2 3)                                       # 여기 GPU 번호들을 바꾸고
declare -A GPU_PORT=([1]=8000 [2]=8001 [3]=8002)   # 여기 키(대괄호 안 숫자)도 같은 번호로 맞추기
```
예를 들어 GPU 5, 6, 7로 바꾸고 싶으면:
```bash
GPUS=(5 6 7)
declare -A GPU_PORT=([5]=8000 [6]=8001 [7]=8002)
```
**포트 번호(8000/8001/8002)는 절대 바꾸지 마세요** — `main.py`의 `EVAL_PORTS`가 이 3개 포트를 고정으로 바라봅니다. GPU 번호만 바뀌는 거고 포트-역할 매핑은 그대로 유지해야 합니다.

**2) 학습용 GPU — `main.py` 실행할 때 `CUDA_VISIBLE_DEVICES`로 지정**
```bash
CUDA_VISIBLE_DEVICES=<원하는 GPU 번호> python main.py <persona_idx>
```
vLLM이 쓰는 GPU와 겹치지만 않으면 됩니다. 스크립트를 고칠 필요 없이 실행할 때마다 이 환경변수만 바꾸면 됩니다.

---

## 3. Step 1 — vLLM 서버 기동

```bash
conda activate doctor_prompt
bash run_vllm_all.sh
```

- GPU 1/2/3에 각각 vLLM API 서버를 띄우고 포트 **8000/8001/8002**로 응답합니다 (이 포트 번호는 `main.py`의 `EVAL_PORTS`와 반드시 일치해야 합니다).
- 최신 GPU 세대(Blackwell, sm_120)에서 `flashinfer`가 시스템 nvcc(구버전)를 오인식하는 문제를 우회하기 위한 `CUDA_HOME`/`LD_PRELOAD` 설정이 스크립트 안에 포함돼 있습니다. 굳이 손댈 필요 없습니다.
- **워치독/자동 재시작 없음.** 서버가 죽으면 그냥 죽은 채로 남습니다 — 의도된 동작입니다(과거 워치독이 재시작 폭주를 일으킨 적이 있어 제거됨). 죽었으면 스크립트를 다시 실행하세요.
- 준비 여부 확인:
  ```bash
  for p in 8000 8001 8002; do curl -sf -m 3 "http://localhost:$p/v1/models" > /dev/null && echo "$p OK" || echo "$p DOWN"; done
  ```
- 완전히 끄려면:
  ```bash
  kill $(cat /tmp/run_vllm_all_$USER.pid)
  # 또는
  pkill -f "vllm.entrypoints.openai.api_server"
  ```

---

## 4. Step 2 — Instruction 라벨링

`data/label_170_persona<N>.pkl`이 이미 있으면 **이 단계는 건너뛰어도 됩니다** (`main.py`가 자동으로 재사용합니다). 새 persona로 처음부터 라벨링하고 싶을 때만 실행하세요. `data/patient_profile_original.json`이 준비돼 있어야 합니다(2.3절).

**persona 2(기본값)**:
```bash
python label_170_persona2.py \
    --vllm_ports 8000 8001 8002 \
    --workers 32 \
    --n_rollouts 10
```

**다른 persona로 라벨링** — `--persona <0~9>`만 추가하면 됩니다(예: 6번):
```bash
python label_170_persona2.py \
    --persona 6 \
    --vllm_ports 8000 8001 8002 \
    --workers 32 \
    --n_rollouts 10
```
`--out`을 안 주면 `data/label_170_persona<번호>.json`/`.pkl`로 자동 저장되고, pkl 안의
`persona` 값도 그 번호에 해당하는 `PERSONA_KEYS` 값으로 정확히 채워집니다 — `main.py <그 번호>`를
실행하면 이 파일을 바로 찾아서 씁니다(5절 참고).

- 15,850개 instruction × `n_rollouts`(기본 10)회를, 170명 환자 풀에서 랜덤 샘플링해 굴리고 accuracy를 계산합니다.
- 대화 전문은 `<out 파일명>_dialogs/`에 instruction별 JSONL로 저장됩니다.
- `--save_every`(기본 100)마다 체크포인트(`*.ckpt.json`) 저장 → 죽어도 이어서 진행됩니다.
- 결과는 `.json`(사람이 보기용)과 `.pkl`(main.py가 읽는 용도) 둘 다 저장됩니다.

이렇게 생성된 `data/label_170_persona<N>.pkl`은 실제 환자 hadm_id+진단명을 담고 있으므로 **재배포하지 마세요** (2.3절).

---

## 5. Step 3 — RL 학습 (`main.py`)

```bash
CUDA_VISIBLE_DEVICES=<학습에 쓸 GPU 번호> python main.py <persona_idx>
```

예 (persona 2, GPU 3 사용):
```bash
CUDA_VISIBLE_DEVICES=0 python main.py 2
```

vLLM 서버(Step 1)가 8000/8001/8002에 떠 있어야 하고, 학습에 쓰는 GPU는 vLLM이 쓰는 GPU(1/2/3)와 겹치지 않게 고르세요.

> **epoch 0의 초기 라벨 파일은 persona 번호로 자동으로 찾습니다** (`main.py`의
> `_LABEL_PATH_BY_PERSONA`):
> ```python
> _LABEL_PATH_BY_PERSONA = {
>     "0": "./data/label_per_patient_reward.pkl",
> }
> label_path = _LABEL_PATH_BY_PERSONA.get(arg1, f"./data/label_170_persona{arg1}.pkl")
> ```
> 즉 `main.py 0` → `label_per_patient_reward.pkl`(예외 매핑), `main.py 2` → `label_170_persona2.pkl`,
> `main.py 6` → `label_170_persona6.pkl`(관례상 이름) 이런 식으로 **명령어만 바꾸면 자동으로 대응되는
> 파일을 찾습니다.** 단, 그 persona의 라벨링 파일이 아직 없으면(1, 3~9 등) 4절 명령어로 먼저
> 라벨링부터 해야 합니다 — 없는 상태로 그냥 돌리면 `main.py`가 `data/instruction_initial.pkl`을
> 원본으로 삼아 자체적으로 5명 고정 환자 방식(`label_instructions_5patients`)으로 새로 라벨링을
> 시작합니다(4절 명령어로 미리 170명 풀 기준의 정교한 라벨을 만들어두는 걸 권장합니다).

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

- **epoch 0** — "warmup": `data/label_170_persona<N>.pkl`의 기존 라벨(reward)로 오프라인 RL 학습.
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

`tools/` 폴더의 보조 스크립트로 결과를 더 분석/시각화할 수 있습니다 (`plot_epoch_acc.py`, `analyze_disease_acc.py` 등 — 각 스크립트 상단 docstring 참고).

---

## 7. 알려진 이슈 / 주의사항

1. **`label_170_persona2.py`의 `--pkl`/`--patient_db` 기본값은 이제 `data/` 밑을 가리킵니다** (`./data/instruction_initial_label.pkl`, `./data/patient_profile_original.json`). 다른 경로를 쓰려면 명시적으로 넘기세요. `--persona`로 다른 persona도 라벨링 가능합니다(기본값 2).
2. **pkl 파일 안의 persona 값이 진짜 근거입니다.** 파일명(`label_170_personaN.pkl`)만 보고 믿지 말고, 실제로 열어서 `d["persona"]`를 확인하세요:
   ```bash
   python -c "import pickle; d=pickle.load(open('data/label_170_persona2.pkl','rb')); print(d['persona'])"
   ```
3. **vLLM 서버는 자동 재시작되지 않습니다.** `main.py` 실행 중 8000/8001/8002 커넥션 에러가 나면, 먼저 vLLM 프로세스가 살아있는지/GPU가 다른 프로세스로 꽉 찼는지 확인하고 `run_vllm_all.sh`를 다시 실행하세요.
4. **`data/patient_profile_original.json`, `data/label_170_persona<N>.pkl`은 저장소에 포함돼 있지 않습니다.** MIMIC 파생 데이터라 재배포할 수 없어서이며, 각자 준비해야 합니다(2.3절).
