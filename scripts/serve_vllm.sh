#!/usr/bin/env bash
# Start one OpenAI-compatible vLLM server for a PromptCraft role, in the background.
#
#   scripts/serve_vllm.sh agent   # agent LLM + parser + in-loop judge   -> :${AGENT_PORT:-8001}
#   scripts/serve_vllm.sh judge   # evaluation judge (different model)   -> :${JUDGE_PORT:-8002}
#   scripts/serve_vllm.sh stop    # stop the servers started by this script
#
# The PID goes to logs/vllm-<role>.pid and the log to logs/vllm-<role>.log. The script returns once
# /health answers. Override the models, ports and memory share with the environment variables below.
set -euo pipefail

AGENT_MODEL=${AGENT_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}
AGENT_NAME=${AGENT_NAME:-qwen2.5-vl-7b}
JUDGE_MODEL=${JUDGE_MODEL:-OpenGVLab/InternVL3-8B}
JUDGE_NAME=${JUDGE_NAME:-internvl3-8b}
AGENT_PORT=${AGENT_PORT:-8001}
JUDGE_PORT=${JUDGE_PORT:-8002}
# Share of GPU memory vLLM may take. SDXL + SDXL-Turbo in fp16 need ~14 GB next to it.
GPU_UTIL=${GPU_UTIL:-0.55}
AGENT_GPU_UTIL=${AGENT_GPU_UTIL:-$GPU_UTIL}   # agent shares the GPU with the SDXL pipelines
JUDGE_GPU_UTIL=${JUDGE_GPU_UTIL:-$GPU_UTIL}   # the judge stages run alone on the GPU
VLLM_DTYPE=${VLLM_DTYPE:-auto}               # 'half' on V100/P100 (no bf16)
MAX_LEN=${MAX_LEN:-8192}
# One image per request and no video. Disabling video also skips vLLM 0.11's dummy-video profiling,
# which crashes with recent Pillow ("Cannot handle this data type: (1, 1, 3), <i8").
MM_LIMIT=${MM_LIMIT:-'{"image": 1, "video": 0}'}
VLLM=${VLLM:-vllm}            # e.g. VLLM=~/envs/vllm/bin/vllm when vLLM lives in its own env
LOG_DIR=${LOG_DIR:-logs}
mkdir -p "$LOG_DIR"

wait_healthy() {  # port, pidfile, served name
  for _ in $(seq 1 180); do
    # healthy AND serving our model: a server of another job on the same port must not count
    if curl -sf --noproxy "*" "http://127.0.0.1:$1/v1/models" 2>/dev/null | grep -q "\"$3\""; then return 0; fi
    if ! kill -0 "$(cat "$2")" 2>/dev/null; then
      echo "vLLM exited. Errors in ${2%.pid}.log:" >&2
      grep -E "Error|Exception" "${2%.pid}.log" | grep -v 'File "' | head -15 >&2; return 1
    fi
    sleep 5
  done
  echo "vLLM on :$1 did not become healthy in 15 min; last lines of ${2%.pid}.log:" >&2
  tail -40 "${2%.pid}.log" >&2; return 1
}

start() {  # role, hf model, served name, port, gpu share, extra args...
  local role=$1 model=$2 name=$3 port=$4 UTIL=$5; shift 5
  local pidf="$LOG_DIR/vllm-$role.pid"
  if [[ -f $pidf ]] && kill -0 "$(cat "$pidf")" 2>/dev/null; then echo "$role server already running"; return 0; fi
  nohup "$VLLM" serve "$model" --served-model-name "$name" --port "$port" \
    --gpu-memory-utilization "$UTIL" --dtype "$VLLM_DTYPE" --max-model-len "$MAX_LEN" --limit-mm-per-prompt "$MM_LIMIT" "$@" \
    >"$LOG_DIR/vllm-$role.log" 2>&1 &
  echo $! >"$pidf"
  echo "starting $role server ($model as '$name') on :$port ..."
  wait_healthy "$port" "$pidf" "$name"
  echo "$role server ready: http://127.0.0.1:$port/v1"
}

stop() {
  for role in agent judge; do
    local pidf="$LOG_DIR/vllm-$role.pid"
    if [[ -f $pidf ]]; then
      kill "$(cat "$pidf")" 2>/dev/null || true
      # wait until the GPU memory is released before the next stage loads a model
      for _ in $(seq 1 60); do kill -0 "$(cat "$pidf")" 2>/dev/null || break; sleep 2; done
      rm -f "$pidf"; echo "stopped $role server"
    fi
  done
}

case "${1:-}" in
  agent) start agent "$AGENT_MODEL" "$AGENT_NAME" "$AGENT_PORT" "$AGENT_GPU_UTIL" ;;
  judge) start judge "$JUDGE_MODEL" "$JUDGE_NAME" "$JUDGE_PORT" "$JUDGE_GPU_UTIL" --trust-remote-code ;;
  stop)  stop ;;
  *) echo "usage: $0 agent|judge|stop" >&2; exit 2 ;;
esac
