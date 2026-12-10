# Source this at the start of every job:   source scripts/use_envs.sh
# Unpacks /scratch/$USER/envs.tar (built by scripts/setup_envs.sh) onto this node's local disk
# once, then points PY and VLLM at it. Model weights stay in $HF_HOME on /scratch: they are a few
# large files, which the shared file system handles well.
LOCAL=/tmp/$USER
ARCHIVE=${ENV_ARCHIVE:-/scratch/$USER/envs.tar}
# re-unpack when the node holds nothing, a partial copy, or another archive (A100 vs V100 builds)
if [[ ! -x $LOCAL/envs/promptcraft/bin/python || ! -x $LOCAL/envs/vllm/bin/vllm
      || "$(cat "$LOCAL/envs/.archive" 2>/dev/null)" != "$(basename "$ARCHIVE")" ]]; then
  [[ -f $ARCHIVE ]] || { echo "missing $ARCHIVE: run 'sbatch scripts/setup_envs.sh' first" >&2; return 1; }
  echo "unpacking $ARCHIVE to $LOCAL ..."
  rm -rf "$LOCAL/envs" && mkdir -p "$LOCAL" && tar -xf "$ARCHIVE" -C "$LOCAL"
  basename "$ARCHIVE" > "$LOCAL/envs/.archive"
fi
export PY=$LOCAL/envs/promptcraft/bin/python
export VLLM=$LOCAL/envs/vllm/bin/vllm
export HF_HOME=${HF_HOME:-/scratch/$USER/hf}
export PYTHONDONTWRITEBYTECODE=1
# compute nodes use an HTTP proxy; local vLLM servers must be reached directly (curl and httpx both
# honor these variables, and the proxy answers 503 for 127.0.0.1)
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}" NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
echo "PY=$PY  VLLM=$VLLM  HF_HOME=$HF_HOME"
