#!/bin/bash -l
# SLURM job for the Phase 2 pipeline. Submit from the repo root after `sbatch scripts/setup_envs.sh`:
#   sbatch --export=ALL,LIMIT=1,MODELS=sdxl-turbo scripts/phase2.sbatch   # smoke test, ~5 prompts
#   sbatch --export=ALL,LIMIT=5 scripts/phase2.sbatch                     # pilot, 25 prompts
#   sbatch scripts/phase2.sbatch                                          # full run
# If the job hits its time limit, submit it again: every stage resumes.
# Explorer: course account, A100 (40/80 GB) in the 8-hour `gpu` partition. V100s (32 GB, no bf16) are too small.
# Override on the command line if needed, e.g.  sbatch --gres=gpu:h200:1 scripts/phase2.sbatch
#SBATCH --job-name=promptcraft
#SBATCH --account=info7375.202710
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/phase2-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs
nvidia-smi --query-gpu=name,memory.total --format=csv
mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if (( mem < ${MIN_GPU_MB:-38000} )); then   # the V100 profile sets MIN_GPU_MB=30000
  echo "This GPU has ${mem} MiB. The default setup needs >= 40 GB (vLLM 7B + two SDXL pipelines)." >&2
  echo "Resubmit with a bigger GPU (e.g. --gres=gpu:a100:1), or with MODELS=sdxl-turbo GPU_UTIL=0.6" >&2
  echo "AGENT_MODEL=Qwen/Qwen2.5-VL-7B-Instruct-AWQ JUDGE_MODEL=OpenGVLab/InternVL3-2B for a 24 GB card." >&2
  [[ ${FORCE_SMALL_GPU:-0} == 1 ]] || exit 1
fi
source scripts/use_envs.sh
if [[ ${PROFILE:-} == v100 ]]; then   # 32 GB, no bf16: smaller agent, fp16, per-stage GPU shares
  export AGENT_MODEL=${AGENT_MODEL:-Qwen/Qwen2.5-VL-3B-Instruct} AGENT_NAME=${AGENT_NAME:-qwen2.5-vl-3b}
  export VLLM_DTYPE=half AGENT_GPU_UTIL=${AGENT_GPU_UTIL:-0.4} JUDGE_GPU_UTIL=${JUDGE_GPU_UTIL:-0.85}
  echo "V100 profile: agent $AGENT_MODEL, fp16, agent share $AGENT_GPU_UTIL, judge share $JUDGE_GPU_UTIL"
fi
bash scripts/run_phase2.sh
