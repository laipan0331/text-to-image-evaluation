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
ARCHIVE=${ENV_ARCHIVE:-/scratch/$USER/envs.tar}
export PIP_CACHE_DIR=$LOCAL/pip-cache PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
step() { echo; echo "=== $(date '+%H:%M:%S') $* ==="; }

module load anaconda3/2024.06
step "node $(hostname), local disk:"; df -h /tmp | tail -1
rm -rf "$LOCAL/envs"; mkdir -p "$LOCAL/envs" "$REPO/logs"

step "1/4 vLLM environment"
python3 -m venv "$LOCAL/envs/vllm"
"$LOCAL/envs/vllm/bin/pip" install -q -U pip
"$LOCAL/envs/vllm/bin/pip" install -q vllm
# read the version from package metadata: `vllm --version` probes for a GPU and fails on CPU nodes
"$LOCAL/envs/vllm/bin/python" -c "import importlib.metadata as m; print('vllm', m.version('vllm'))"
test -x "$LOCAL/envs/vllm/bin/vllm"

step "2/4 PromptCraft environment"
python3 -m venv "$LOCAL/envs/promptcraft"
"$LOCAL/envs/promptcraft/bin/pip" install -q -U pip
"$LOCAL/envs/promptcraft/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cu121
"$LOCAL/envs/promptcraft/bin/pip" install -q -e "$REPO[app,test]"

step "3/4 tests"
cd "$REPO" && "$LOCAL/envs/promptcraft/bin/python" -m pytest tests -q -p no:cacheprovider

step "4/4 archive -> $ARCHIVE"
tar -cf "$ARCHIVE.part" -C "$LOCAL" envs && mv "$ARCHIVE.part" "$ARCHIVE"
ls -lh "$ARCHIVE"
echo; echo "SETUP OK"
