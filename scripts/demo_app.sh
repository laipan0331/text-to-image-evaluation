#!/usr/bin/env bash
# Run the PromptCraft chat app on a GPU node (for the demo video and the usability study).
# Get a node first:  srun -A info7375.202710 -p gpu --gres=gpu:a100:1 --mem=64G --time=02:00:00 --pty bash
#   (V100: srun -A info7375.202710 -p courses-gpu --gres=gpu:v100-sxm2:1 --mem=64G --time=02:00:00 --pty bash, then PROFILE=v100 ENV_ARCHIVE=/scratch/$USER/envs_v100.tar)
# Starts the agent vLLM server, then Gradio on 0.0.0.0:${PORT:-7860}. From your laptop:
#   ssh -L 7860:<gpu-node>:7860 <user>@<login-node>     then open http://localhost:7860
# or set SHARE=1 for a temporary public gradio.live link.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/use_envs.sh   # unpacks the environments onto this node's /tmp
if [[ ${PROFILE:-} == v100 ]]; then   # same settings as the V100 runs in the paper (see phase2.sbatch)
  export AGENT_MODEL=${AGENT_MODEL:-Qwen/Qwen2.5-VL-3B-Instruct} AGENT_NAME=${AGENT_NAME:-qwen2.5-vl-3b}
  export VLLM_DTYPE=half AGENT_GPU_UTIL=${AGENT_GPU_UTIL:-0.4}
fi
AGENT_NAME=${AGENT_NAME:-qwen2.5-vl-7b}
export AGENT_NAME
export PROMPTCRAFT_LLM_BASE_URL=${PROMPTCRAFT_LLM_BASE_URL:-http://127.0.0.1:${AGENT_PORT:-8001}/v1}
export PROMPTCRAFT_LOOP_JUDGE_BASE_URL=${PROMPTCRAFT_LOOP_JUDGE_BASE_URL:-$PROMPTCRAFT_LLM_BASE_URL}
trap 'scripts/serve_vllm.sh stop' EXIT
scripts/serve_vllm.sh agent
${PY:-python} -m t2i_eval app --models "${MODEL:-sdxl}" --llm-model "$AGENT_NAME" --loop-judge-model "$AGENT_NAME" \
    --host 0.0.0.0 --port "${PORT:-7860}" ${SHARE:+--share}
