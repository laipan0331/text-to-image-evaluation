#!/usr/bin/env bash
# Full Phase 2 pipeline on one GPU node. Every stage resumes, so rerunning after a crash or a
# SLURM timeout continues where it stopped.
#
#   LIMIT=5 scripts/run_phase2.sh      # pilot: 5 prompts per category (25 prompts)
#   scripts/run_phase2.sh              # full bank: 150 prompts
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
SERVE=scripts/serve_vllm.sh
trap '$SERVE stop' EXIT

step() { echo; echo "=== $(date '+%H:%M:%S') $* ==="; }

step "1/6 condition A images"
$PY -m t2i_eval generate --models $MODELS $LIMIT_ARG

step "2/6 evaluation judge on condition A + capability profile"
$SERVE judge
$PY -m t2i_eval judge --judge-model "$JUDGE_NAME" --loop-judge-model "$AGENT_NAME"
$PY -m t2i_eval analyze
$SERVE stop

step "3/6 conditions B, C, D"
$SERVE agent
$PY -m t2i_eval agent-run --conditions B C D --models $MODELS $LIMIT_ARG \
    --llm-model "$AGENT_NAME" --loop-judge-model "$AGENT_NAME"
$SERVE stop

step "4/6 failure-case knowledge base"
$PY -m t2i_eval kb-build

step "5/6 evaluation judge on B, C, D"
$SERVE judge
$PY -m t2i_eval judge --judge-model "$JUDGE_NAME" --loop-judge-model "$AGENT_NAME"
$SERVE stop

step "6/6 metrics, human-rating sheets, analysis"
$PY -m t2i_eval metrics --aesthetic laion
[[ -f outputs/human/annotation_key.csv ]] || $PY -m t2i_eval human-export
$PY -m t2i_eval analyze
echo; echo "Done. Results: outputs/analysis.json  Records: outputs/records.json"
