#!/bin/bash -l
# One-time setup on a cluster whose shared file systems are slow for small files.
# Builds both Python environments on the compute node's local disk (/tmp), runs the tests,
# and saves them as ONE archive: /scratch/$USER/envs.tar. Jobs unpack it with scripts/use_envs.sh.
#
# Run it as a background job from the repo root (you can close the browser afterwards):
#   sbatch scripts/setup_envs.sh
#   tail -f setup-<jobid>.out          # progress; ends with "SETUP OK"
#SBATCH --job-name=pc-setup
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=setup-%j.out
set -euo pipefail

REPO=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
LOCAL=/tmp/$USER
# Explorer's GPU driver supports CUDA <= 12.8. Default PyPI wheels now target CUDA 13 and fall back to
# CPU (torch) or fail to start (vLLM), so pin CUDA-12.8 builds and check them after installing.
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}
VLLM_SPEC=${VLLM_SPEC:-vllm==0.11.0}    # built against torch 2.8.0 + CUDA 12.8
# V100 (Volta): PyTorch's cu128 wheels dropped sm_70, so build a second archive with cu126 torch:
#   sbatch --export=ALL,TORCH_INDEX=https://download.pytorch.org/whl/cu126,VLLM_TORCH_INDEX=https://download.pytorch.org/whl/cu126,ENV_ARCHIVE=/scratch/$USER/envs_v100.tar scripts/setup_envs.sh
VLLM_TORCH_INDEX=${VLLM_TORCH_INDEX:-}
ARCHIVE=${ENV_ARCHIVE:-/scratch/$USER/envs.tar}
export PIP_CACHE_DIR=$LOCAL/pip-cache PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
step() { echo; echo "=== $(date '+%H:%M:%S') $* ==="; }

module load anaconda3/2024.06
step "node $(hostname), local disk:"; df -h /tmp | tail -1
rm -rf "$LOCAL/envs"; mkdir -p "$LOCAL/envs" "$REPO/logs"

cuda_check() {  # env name: torch in that env must be a CUDA 12.x build
  "$LOCAL/envs/$1/bin/python" -c "import torch; v = torch.version.cuda or 'cpu'; print('$1: torch', torch.__version__, 'CUDA', v); assert v.startswith('12.'), 'needs a CUDA 12.x build, got ' + v"
}

step "1/4 vLLM environment ($VLLM_SPEC)"
python3 -m venv "$LOCAL/envs/vllm"
"$LOCAL/envs/vllm/bin/pip" install -q -U pip
if [[ -n $VLLM_TORCH_INDEX ]]; then   # torch first, so vLLM keeps this build (same version, other CUDA)
  "$LOCAL/envs/vllm/bin/pip" install -q "torch==2.8.0" "torchvision==0.23.0" --index-url "$VLLM_TORCH_INDEX"
fi
"$LOCAL/envs/vllm/bin/pip" install -q "$VLLM_SPEC" "transformers<5"   # vLLM 0.11 predates transformers 5
cuda_check vllm
# read the version from package metadata: `vllm --version` probes for a GPU and fails on CPU nodes
"$LOCAL/envs/vllm/bin/python" -c "import importlib.metadata as m; print('vllm', m.version('vllm'))"
test -x "$LOCAL/envs/vllm/bin/vllm"

step "2/4 PromptCraft environment"
python3 -m venv "$LOCAL/envs/promptcraft"
"$LOCAL/envs/promptcraft/bin/pip" install -q -U pip
"$LOCAL/envs/promptcraft/bin/pip" install -q torch torchvision --index-url "$TORCH_INDEX"
# the CUDA build is already installed, so pip keeps it instead of pulling the CUDA-13 default
"$LOCAL/envs/promptcraft/bin/pip" install -q -e "$REPO[app,test]"
cuda_check promptcraft

step "3/4 tests"
cd "$REPO" && "$LOCAL/envs/promptcraft/bin/python" -m pytest tests -q -p no:cacheprovider

step "4/4 archive -> $ARCHIVE"
basename "$ARCHIVE" > "$LOCAL/envs/.archive"   # lets use_envs.sh tell archives apart
tar -cf "$ARCHIVE.part" -C "$LOCAL" envs && mv "$ARCHIVE.part" "$ARCHIVE"
ls -lh "$ARCHIVE"
echo; echo "SETUP OK"
