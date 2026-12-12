# PromptCraft: evaluation-driven agentic chatbot for text-to-image creation

This repo implements the system described in the paper *PromptCraft: An Evaluation-Driven Agentic Chatbot for Text-to-Image Creation* (final paper: [docs/paper/main.tex](docs/paper/main.tex); results: [results_cluster/](results_cluster/)):

- **The offline benchmark** (5 categories, 2 models). It produces condition A (direct prompts) and the model-capability profile.
- **The PromptCraft agent.** A requirement parser turns the user's messages into an element checklist. The retriever (RAG) searches guides, the capability profile and past failure cases. A ReAct-style agent calls the `generate_image` tool. The in-loop MLLM judge scores each element. The iteration controller decides whether to stop, and every round goes to a log store. The user gets a design-language explanation and can work in a chat CLI or a Gradio front end.
- **The Phase 2 protocol.** It compares conditions A–D with a separate evaluation judge, CLIPScore and an aesthetic score, with bootstrap confidence intervals and case studies. The code also supports blind human ratings and agreement statistics (`human_eval.py`). The final paper does not use them: with the instructor's approval, it relies on automatic metrics and case studies.

**Tool-side guards** (both on by default): `generation.clamp_params` clamps the sampler settings the agent asks for to each model's working range (SDXL: 20–50 steps, CFG 3–9; SDXL-Turbo: 1–4 steps, CFG 0, no negative prompt). In `agent.py`, a round that would repeat an earlier one exactly (same prompt, negative prompt, steps, CFG and seed) gets a fresh seed. Turn them off with `--no-clamp` and `--no-repeat-guard`; the paper's guard ablation compares none / clamp / clamp + reseed.

## Paper-to-code map

| Paper | Code |
| --- | --- |
| Five categories, 100–200 prompts, fixed seeds | `dataset.py` (5 × 30 = 150 prompts; one fixed seed per prompt, shared by all models and conditions) |
| JSON element checklist (`objects`, `relations`, `text`, `style`) | `dataset.py`: `checklist` per prompt, flattened into atomic `elements`. Adds `attributes` for chat constraints such as "the background is warm yellow" |
| (b) Requirement parser: user text → elements; user edits re-enter at the parser | `req_parser.py`: `LLMParser` edits the current checklist turn by turn and validates the LLM's output. `RuleParser` is an offline fallback |
| (c) Retriever over the three-part knowledge base | `knowledge.py`: guidelines `data/kb/guidelines.json`, capability profile `outputs/capability_profile.json`, failure library `outputs/kb/failure_cases.json`; TF-IDF retrieval filtered by element kind and model |
| (a) ReAct-style agent LLM, multi-turn | `agent.py`: `LLMComposer` writes thought → prompt and parameters, then makes the tool call; it sees the judge's per-element observations. `ChatSession` keeps multi-turn state |
| (d) Tools `generate_image(prompt, negative prompt, model, seed, steps, CFG)`, `clip_score`, `aesthetic_score`, `mllm_judge` | `generation.py` `DiffusersGenerator`; `metrics.py`; `judge.py` |
| Only failed elements are fed back into the rewrite | `agent.failed_elements`; the composer is told to keep the wording of elements that passed |
| (e) Iteration controller: stop when all pass, after at most 4 rounds, or after 2 rounds without improvement | `PromptCraftAgent.run` (`max_rounds=4`, `patience=2`). Score = element pass rate, with CLIPScore as tie-breaker when `--loop-metrics` is on. The best round is returned |
| (f) Log store: per-round prompt, parameters, seed, image path, scores | `agent.LogStore` → `outputs/logs/*.jsonl` |
| Final image + design-language explanation | `agent.LLMExplainer` (vision LLM: composition, color, hierarchy, honest failure notes) |
| (g) Gradio chat front end | `app.py`: the chat streams every round (thought, prompt, judge verdicts), then posts the final image and the design note. Side panels show the best round, all rounds and the element checklist; Regenerate, New chat and Download buttons |
| Two models: SDXL, SDXL-Turbo (quality–speed trade-off) | `generation.MODELS` |
| Conditions (A) direct, (B) one-shot rewrite, (C) agent + RAG, (D) agent without RAG | A: `generate` stage. B/C/D: `conditions.py` (`agent-run` stage) |
| Element pass rate by category, CLIPScore, aesthetic, human ratings, rounds, latency, cost | `analysis.py`: `condition_summary`, `category_table`, `paired_gain_vs_baseline` (per-prompt gain over A with bootstrap CI) |
| Model-capability profile ("accuracy drops for counts above 3") | `analysis.capability_profile`, built from condition A only, so it describes the model rather than the agent |
| Failed prompts with their successful rewrites | `knowledge.harvest_failure_cases` (`kb-build` stage) |
| In-loop judge ≠ evaluation judge | `judge.process_judge_batch` raises if the evaluation judge equals `--loop-judge-model` or any record's stored `loop_judge_name`. `condition_summary` also reports `loop_minus_eval_pass_rate`, a check on whether the agent learned to please the loop judge |
| 1–5 rubric with anchors; blind, randomized; overlap items; Cohen's κ / Krippendorff's α | `human_eval.py`. Annotators get opaque image copies, because original paths name the model and condition. Anchors go to `rubric.json` |
| Usability study with 3–5 users | `docs/usability_study.md` |
| Spearman correlation of metrics vs humans, and case studies | `analysis.metric_human_correlation`, `analysis.disagreement_cases` |

## Setup

```bash
pip install -e .            # add .[app] for the Gradio front end, .[test] for pytest
```

The LLM, the in-loop judge and the evaluation judge are model names on OpenAI-compatible endpoints. The in-loop judge and the evaluation judge must be different models. Each role can have its own server: `PROMPTCRAFT_LLM_BASE_URL`, `PROMPTCRAFT_LOOP_JUDGE_BASE_URL` and `PROMPTCRAFT_JUDGE_BASE_URL` (or the `--*-base-url` flags), falling back to `OPENAI_BASE_URL`. A self-hosted server needs no `OPENAI_API_KEY`.

**Default deployment (no paid API):** one GPU node with vLLM serving Qwen2.5-VL-7B (agent, parser and in-loop judge) and InternVL3-8B (evaluation judge), plus SDXL and SDXL-Turbo in diffusers. `scripts/` holds the vLLM launcher, the full pipeline, a SLURM job and the demo launcher. See [docs/gpu_setup.md](docs/gpu_setup.md).

```bash
sbatch --export=ALL,LIMIT=5 scripts/phase2.sbatch   # pilot, 25 prompts
sbatch scripts/phase2.sbatch                        # full run
scripts/demo_app.sh                                 # chat app on a GPU node
```

## Reproducing the paper

The paper's runs used Explorer's V100 (32 GB) nodes: the agent and in-loop judge were Qwen2.5-VL-3B in fp16, and the evaluation judge was InternVL3-8B. The `PROFILE=v100` settings are in `scripts/phase2.sbatch`. The V100 environment archive is built with the cu126 command in `scripts/setup_envs.sh`.

```bash
V="-p courses-gpu --gres=gpu:v100-sxm2:1"
E="ALL,PROFILE=v100,MIN_GPU_MB=30000,ENV_ARCHIVE=/scratch/$USER/envs_v100.tar"
sbatch $V --export=$E,OUT=outputs_v100 scripts/phase2.sbatch                     # main run, 150 prompts x 2 models
sbatch $V --export=$E,OUT=outputs_v100_7b,LIMIT=15,MODELS=sdxl-turbo,AGENT_MODEL=Qwen/Qwen2.5-VL-7B-Instruct,AGENT_NAME=qwen2.5-vl-7b,AGENT_GPU_UTIL=0.62 scripts/phase2.sbatch   # agent-size check
# guard ablation: keep the current C/D results under records_<tag>.json, then rerun C and D (FROM=3 skips condition A)
sbatch $V --export=$E,OUT=outputs_v100,RERUN=C+D,KEEP_AS=noclamp,FROM=3 scripts/phase2.sbatch
```

The records of those runs are in `results_cluster/`: for each run, `records.json` (final, with both guards), `records_clamponly.json` and `records_noclamp.json`, plus `analysis.json` and `capability_profile.json`. The images are not included. Tables and figures for the paper are rebuilt from the records on any machine, with no GPU:

```bash
python scripts/make_paper_assets.py --main results_cluster/outputs_v100/records.json \
    --ablation none=results_cluster/outputs_v100/records_noclamp.json clamp=results_cluster/outputs_v100/records_clamponly.json +reseed=results_cluster/outputs_v100/records.json \
    --small results_cluster/outputs_v100/records.json --large results_cluster/outputs_v100_7b/records.json --out docs/paper
python scripts/make_system_diagram.py      # docs/paper/figures/system_diagram.pdf
python scripts/make_overleaf_zip.py        # promptcraft_paper_overleaf.zip
```

The demo chat app on a V100 node: `PROFILE=v100 ENV_ARCHIVE=/scratch/$USER/envs_v100.tar MODEL=sdxl-turbo SHARE=1 bash scripts/demo_app.sh`.

## Full Phase 2 run

```bash
python -m t2i_eval bank                                   # data/prompt_bank.json
# 1. Condition A and the capability profile (run these first: condition C retrieves the profile)
python -m t2i_eval generate --models sdxl sdxl-turbo
python -m t2i_eval judge   --judge-model <EVAL_JUDGE> --loop-judge-model <LOOP_JUDGE>
python -m t2i_eval analyze                                # writes outputs/capability_profile.json
# 2. Conditions B, C, D (resumable; saves after every prompt)
python -m t2i_eval agent-run --conditions B C D --models sdxl sdxl-turbo \
    --llm-model <LLM> --loop-judge-model <LOOP_JUDGE>
python -m t2i_eval kb-build                               # failure cases for later runs and the chat
# 3. Score the final images of all conditions with the evaluation judge and the metrics
python -m t2i_eval metrics
python -m t2i_eval judge   --judge-model <EVAL_JUDGE> --loop-judge-model <LOOP_JUDGE>
# 4. Human evaluation and final analysis
python -m t2i_eval human-export
python -m t2i_eval analyze --human-sheets outputs/human/annotator_1.csv outputs/human/annotator_2.csv
```

`outputs/analysis.json` then contains `condition_summary` (pass rate with CI, all-pass rate, CLIPScore, aesthetic score, rounds, latency, LLM calls and tokens, stop reasons), `gain_vs_A` per category, the per-category table, inter-annotator agreement, metric–human Spearman correlations and disagreement case studies.

Useful flags: `--limit N` keeps N prompts per category (pilot runs); `--loop-metrics` adds CLIPScore and aesthetic score to every round; `--max-rounds` and `--patience` change the controller; `--overwrite` recomputes existing records instead of resuming; `--aesthetic laion|heuristic` picks the aesthetic scorer (default: LAION aesthetic predictor v2); `--host 0.0.0.0` and `--share` expose the app from a remote node.

**Leakage guard.** Failure cases harvested from a benchmark prompt are never retrieved when the agent runs that same prompt. The capability profile is aggregate statistics from condition A on the same bank; report this when presenting condition C.

## Interactive use

```bash
python -m t2i_eval chat --models sdxl --llm-model <LLM> --loop-judge-model <LOOP_JUDGE>   # terminal, /regen, /quit
python -m t2i_eval app  --models sdxl --llm-model <LLM> --loop-judge-model <LOOP_JUDGE>   # Gradio on :7860
```

## Offline testing

```bash
python -m pytest tests
python -m t2i_eval agent-run --mock --limit 3 --models sdxl     # whole agent pipeline, no GPU or API
python -m t2i_eval chat --mock --models sdxl
python -m t2i_eval judge --judge-model mock
```

`--mock` replaces the LLM with a rule-based composer and parser, the generator with a text-on-canvas image, and the judges with hash-based fakes (`mock-loop` in the loop, `mock` for evaluation). Mock scores are meaningless. In mock mode, conditions C and D behave the same, because the template composer ignores retrieved context.

## Known limitations

- The agent is "ReAct-style": every round has a logged thought and one fixed `generate_image` action, followed by the judge's observation. The LLM does not choose freely among tools.
- `RuleParser` only knows the benchmark vocabulary. Use `LLMParser` (the default when `--llm-model` is set) for real requests.
- Retrieval uses TF-IDF, not dense embeddings. The knowledge base is small and keyword-heavy, but dense retrieval can be swapped in behind `Retriever.retrieve`.
- The Gradio layout itself is not tested in CI; its message rendering and round streaming are unit-tested, and the app was checked end to end in mock mode with `gradio_client`.
- The LAION aesthetic predictor was trained on photographs and art ratings; it is a coarse signal for flat posters and text-heavy images.
- The guidelines in `data/kb/guidelines.json` are general prompting advice, not measured results. Measured claims come only from the capability profile.
- The SDXL-Turbo latency study (the paper's optional extension) needs a GPU run; the latency columns are already in `condition_summary`.
- The in-loop judge is lenient: it accepts far more elements than the evaluation judge. In the paper's runs, 37% of the agent's "all elements pass" stops were failed by the evaluation judge. See the Limitations section of the paper.
