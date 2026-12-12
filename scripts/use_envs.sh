# Source this at the start of every job:   source scripts/use_envs.sh
# Unpacks /scratch/$USER/envs.tar (built by scripts/setup_envs.sh) onto this node's local disk
# once, then points PY and VLLM at it. Model weights stay in $HF_HOME on /scratch: they are a few
# large files, which the shared file system handles well.
LOCAL=/tmp/$USER
ENV_TAR=${ENV_ARCHIVE:-/scratch/$USER/envs.tar}
# re-unpack when the node holds nothing, a partial copy, or another archive (A100 vs V100 builds)
# Jobs that share a node share /tmp/$USER: hold a lock so a second job waits for an unpack in progress
# instead of deleting it. (A node never runs jobs that need two different archives at once in practice;
# if it did, the later job would wait for the lock and then replace the environment.)
mkdir -p "$LOCAL"
exec 9>"$LOCAL/.envs.lock"
flock 9
if [[ ! -x $LOCAL/envs/promptcraft/bin/python || ! -x $LOCAL/envs/vllm/bin/vllm
      || "$(cat "$LOCAL/envs/.archive" 2>/dev/null)" != "$(basename "$ENV_TAR")" ]]; then
  [[ -f $ENV_TAR ]] || { flock -u 9; echo "missing $ENV_TAR: run 'sbatch scripts/setup_envs.sh' first" >&2; return 1; }
  echo "unpacking $ENV_TAR to $LOCAL ..."
  rm -rf "$LOCAL/envs" && tar -xf "$ENV_TAR" -C "$LOCAL"
  basename "$ENV_TAR" > "$LOCAL/envs/.archive"
fi
flock -u 9
export PY=$LOCAL/envs/promptcraft/bin/python
export VLLM=$LOCAL/envs/vllm/bin/vllm
export HF_HOME=${HF_HOME:-/scratch/$USER/hf}
export PYTHONDONTWRITEBYTECODE=1
# compute nodes use an HTTP proxy; local vLLM servers must be reached directly (curl and httpx both
# honor these variables, and the proxy answers 503 for 127.0.0.1)
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}" NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
# Several jobs can share one node (e.g. 4 V100s on d1004), so every job gets its own vLLM ports and
# its own pid/log directory, derived from the job id. Fixed ports let jobs talk to (and stop) each
# other's servers.
export AGENT_PORT=${AGENT_PORT:-$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) * 2 ))}
export JUDGE_PORT=${JUDGE_PORT:-$(( AGENT_PORT + 1 ))}
export LOG_DIR=${LOG_DIR:-logs/vllm-${SLURM_JOB_ID:-local}}
echo "PY=$PY  VLLM=$VLLM  HF_HOME=$HF_HOME  ports=$AGENT_PORT/$JUDGE_PORT  vLLM logs=$LOG_DIR"
