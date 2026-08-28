#!/usr/bin/env bash
set -uo pipefail

SERVED="meta-llama/Llama-3.1-8B-Instruct"
PYTHON="python"
export HF_HOME="${HF_HOME:-/mnt/.cache/huggingface}"

# repo id(meta-llama/Llama-3.1-8B-Instruct)로만 지정하면, HF_HOME/hub/ 캐시가
# 불완전할 경우(.incomplete 블롭) 자동으로 재다운로드를 시도하다가 멈춰버린다
# (2026-08-28 실측: 15GB 넘게 새로 받으려다 안 끝남). 대신 완전한 사본이 있는
# HF_HOME/models/ 쪽 절대경로를 직접 지정한다. 이 경로가 또 사라지면
# `find "$HF_HOME" -iname "config.json" -path "*Llama-3.1-8B-Instruct*"` 로
# 살아있는 스냅샷을 다시 찾아서 여기 갱신할 것.
MODEL="/mnt/.cache/huggingface/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659"

# system nvcc (/usr/bin/nvcc, CUDA 12.0) is too old for flashinfer to recognize
# this machine's Blackwell (sm_120) GPUs, which makes it misreport "requires sm75+".
# Point it at the CUDA toolkit bundled with this conda env instead.
CUDA_HOME="$($PYTHON -c 'import nvidia.cu13 as m; print(m.__path__[0])' 2>/dev/null)"
export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"
export CUDACXX="$CUDA_HOME/bin/nvcc"

# The nvidia-cu13 pip package itself has an internal version skew: its nvcc
# binary self-reports 13.2 but its bundled cuda_runtime_api.h still says
# CUDART_VERSION=13000 (13.0). flashinfer's bundled cccl headers compare those
# two and #error out ("CUDA compiler and CUDA toolkit headers are
# incompatible") even though compiler and headers both come from the same
# package and are actually fine together. NVCC_APPEND_FLAGS is nvcc's own
# env var (applied to every invocation regardless of who calls it) — use it
# to disable that specific compatibility check, which cccl explicitly
# supports for exactly this situation.
export NVCC_APPEND_FLAGS="-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"

# the conda env's bundled libstdc++.so.6 predates GLIBCXX_3.4.32, which the
# flashinfer kernels built by the newer nvcc above require at load time.
# Preload the system's newer libstdc++ so it wins over the env's older copy.
export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"

GPUS=(1 2 3)
declare -A GPU_PORT=([1]=8000 [2]=8001 [3]=8002)   # main.py의 EVAL_PORTS=["8000","8001","8002"]와 맞춤
declare -A GPU_PID
READY_TIMEOUT=60    # 기동 대기 횟수(5초 * 60 = 5분)

PIDFILE="/tmp/run_vllm_all_${USER}.pid"
echo $$ > "$PIDFILE"
echo "[vLLM] PID=$$ (PIDFILE=$PIDFILE)"
echo "[vLLM] 완전히 멈추려면: kill \$(cat $PIDFILE)"

start_vllm() {
    local GPU=$1
    local PORT=${GPU_PORT[$GPU]}
    local LOG="/tmp/vllm_${USER}_gpu${GPU}_port${PORT}.log"

    # 이전 프로세스가 포트를 아직 붙잡고 있으면 완전히 정리 (좀비/핸드셰이크 충돌 방지)
    pkill -9 -f "vllm.entrypoints.openai.api_server.*--port $PORT" 2>/dev/null
    sleep 1

    echo "[vLLM] Starting GPU=$GPU port=$PORT  log=$LOG"
    CUDA_VISIBLE_DEVICES=$GPU $PYTHON -m vllm.entrypoints.openai.api_server \
        --model "$MODEL" \
        --served-model-name "$SERVED" \
        --dtype bfloat16 \
        --max-model-len 8192 \
        --tensor-parallel-size 1 \
        --port "$PORT" \
        --enforce-eager \
        >> "$LOG" 2>&1 &
    GPU_PID[$GPU]=$!
    echo "  PID=${GPU_PID[$GPU]}"
}

is_up() {
    local PORT=$1
    curl -sf -m 3 "http://localhost:$PORT/v1/models" > /dev/null 2>&1
}

wait_ready() {
    local GPU=$1
    local PORT=${GPU_PORT[$GPU]}
    echo -n "  port $PORT (GPU $GPU) ..."
    for i in $(seq 1 "$READY_TIMEOUT"); do
        if is_up "$PORT"; then
            echo " ready"
            return 0
        fi
        if [ "$i" -eq "$READY_TIMEOUT" ]; then echo " TIMEOUT"; fi
        sleep 5
    done
    return 1
}

cleanup() {
    trap - SIGINT SIGTERM EXIT   # 재진입(무한 재귀) 방지
    echo ""
    echo "[vLLM] Stopping all servers..."
    for GPU in "${!GPU_PID[@]}"; do
        kill "${GPU_PID[$GPU]}" 2>/dev/null
    done
    # 이름으로도 한 번 더 정리 (재시작 중이라 GPU_PID에 안 잡힌 프로세스 대비)
    pkill -f "vllm.entrypoints.openai.api_server" 2>/dev/null
    rm -f "$PIDFILE"
    exit 0
}
trap cleanup SIGINT SIGTERM EXIT

# ── 최초 기동 ──────────────────────────────────────────────
for GPU in "${GPUS[@]}"; do
    start_vllm "$GPU"
done

echo ""
echo "Waiting for all servers to be ready..."
for GPU in "${GPUS[@]}"; do
    wait_ready "$GPU"
done

echo ""
echo "All done. Active ports:"
for GPU in "${GPUS[@]}"; do
    PORT=${GPU_PORT[$GPU]}
    is_up "$PORT" && echo "  port $PORT: OK" || echo "  port $PORT: FAILED"
done

# 크래시가 나도 재시작하지 않는다 — 그냥 죽은 채로 둔다.
echo ""
echo "[vLLM] Servers launched. Not monitoring/restarting — Ctrl+C to stop everything."
wait "${GPU_PID[@]}"
