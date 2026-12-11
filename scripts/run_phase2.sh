#!/usr/bin/env bash
# Full Phase 2 pipeline on one GPU node. Every stage resumes, so rerunning after a crash or a
# SLURM timeout continues where it stopped.
#
#   LIMIT=5 scripts/run_phase2.sh      # pilot: 5 prompts per category (25 prompts)
#   scripts/run_phase2.sh              # full bank: 150 prompts
#   OUT=outputs_smoke LIMIT=1 MODELS=sdxl-turbo scripts/run_phase2.sh   # smoke test
#   RERUN=C+D ARCHIVE=noclamp scripts/run_phase2.sh   # keep the old C/D results under *_noclamp, rerun them
#   FROM=3 scripts/run_phase2.sh       # skip stages 1-2 (condition A is already generated and judged)
#
# Only one vLLM server runs at a time, so a single 40 GB GPU is enough:
#   1. condition A images                          (diffusers)
#   2. evaluation judge on A, capability profile   (judge server)
#   3. conditions B, C, D                          (agent server + diffusers)
#   4. failure-case knowledge base
#   5. evaluation judge on B, C, D                 (judge server)
#   6. CLIPScore + LAION aesthetic, human sheets, analysis
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
MODELS=${MODELS:-"sdxl sdxl-turbo"}
AGENT_NAME=${AGENT_NAME:-qwen2.5-vl-7b}
JUDGE_NAME=${JUDGE_NAME:-internvl3-8b}
export AGENT_NAME JUDGE_NAME
export PROMPTCRAFT_LLM_BASE_URL=${PROMPTCRAFT_LLM_BASE_URL:-http://127.0.0.1:${AGENT_PORT:-8001}/v1}
export PROMPTCRAFT_LOOP_JUDGE_BASE_URL=${PROMPTCRAFT_LOOP_JUDGE_BASE_URL:-$PROMPTCRAFT_LLM_BASE_URL}
export PROMPTCRAFT_JUDGE_BASE_URL=${PROMPTCRAFT_JUDGE_BASE_URL:-http://127.0.0.1:${JUDGE_PORT:-8002}/v1}
LIMIT_ARG=${LIMIT:+--limit $LIMIT}
OUT=${OUT:-outputs}          # e.g. OUT=outputs_smoke keeps a smoke test apart from real results
TE="$PY -m t2i_eval --output-dir $OUT"
SERVE=scripts/serve_vllm.sh
trap '$SERVE stop' EXIT

step() { echo; echo "=== $(date '+%H:%M:%S') $* ==="; }
FROM=${FROM:-1}

RERUN=${RERUN:-}; RERUN=${RERUN//+/ }   # "C+D" (sbatch --export cannot carry spaces) == "C D"
if [[ -n ${RERUN:-} ]]; then
  step "0/6 archive and reset conditions $RERUN"
  if [[ -n ${ARCHIVE:-} && ! -e $OUT/records_$ARCHIVE.json ]]; then  # once: a resumed job must not overwrite it
    cp "$OUT/records.json" "$OUT/records_$ARCHIVE.json"
    for c in $RERUN; do
      if [[ -d $OUT/images/$c ]]; then
        mkdir -p "$OUT/images_$ARCHIVE" && mv "$OUT/images/$c" "$OUT/images_$ARCHIVE/$c"
      fi
      for f in "$OUT"/logs/agent-"$c"-*.jsonl; do
        if [[ -e $f ]]; then mv "$f" "${f%.jsonl}.$ARCHIVE.jsonl"; fi
      done
    done
    $TE reset --conditions $RERUN
  elif [[ -z ${ARCHIVE:-} ]]; then
    $TE reset --conditions $RERUN
  else
    echo "$OUT/records_$ARCHIVE.json exists: already archived, resuming"
  fi
fi

if (( FROM <= 1 )); then
step "1/6 condition A images"
$TE generate --models $MODELS $LIMIT_ARG
fi

if (( FROM <= 2 )); then
step "2/6 evaluation judge on condition A + capability profile"
$SERVE judge
$TE judge --judge-model "$JUDGE_NAME" --loop-judge-model "$AGENT_NAME"
$TE analyze
$SERVE stop
fi

step "3/6 conditions B, C, D"
$SERVE agent
$TE agent-run --conditions B C D --models $MODELS $LIMIT_ARG \
    --llm-model "$AGENT_NAME" --loop-judge-model "$AGENT_NAME"
$SERVE stop

step "4/6 failure-case knowledge base"
$TE kb-build

step "5/6 evaluation judge on B, C, D"
$SERVE judge
$TE judge --judge-model "$JUDGE_NAME" --loop-judge-model "$AGENT_NAME"
$SERVE stop

step "6/6 metrics, human-rating sheets, analysis"
$TE metrics --aesthetic laion
[[ -f $OUT/human/annotation_key.csv ]] || $TE human-export
$TE analyze
echo; echo "Done. Results: $OUT/analysis.json  Records: $OUT/records.json"
