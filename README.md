# PromptCraft: evaluation-driven agentic chatbot for text-to-image creation

This repo implements the system described in the paper *PromptCraft: An Evaluation-Driven Agentic Chatbot for Text-to-Image Creation* (Phase 1 preliminary paper):

- **The offline benchmark** (5 categories, 2 models). It produces condition A (direct prompts) and the model-capability profile.
- **The PromptCraft agent.** A requirement parser turns the user's messages into an element checklist. The retriever (RAG) searches guides, the capability profile and past failure cases. A ReAct-style agent calls the `generate_image` tool. The in-loop MLLM judge scores each element. The iteration controller decides whether to stop, and every round goes to a log store. The user gets a design-language explanation and can work in a chat CLI or a Gradio front end.
- **The Phase 2 protocol.** It compares conditions A–D with a separate evaluation judge, blind human ratings, agreement statistics and a metric-bias analysis.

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
| (g) Gradio chat front end | `app.py` (chat, then best round and all rounds, then element checklist and design note; Regenerate and Download) |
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
export OPENAI_API_KEY=...   # any OpenAI-compatible endpoint; set OPENAI_BASE_URL for others
```

The LLM, the in-loop judge and the evaluation judge are all model names on that endpoint. The in-loop judge and the evaluation judge must be different models. Generation needs a GPU for practical speed.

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

Useful flags: `--limit N` keeps N prompts per category (pilot runs); `--loop-metrics` adds CLIPScore and aesthetic score to every round; `--max-rounds` and `--patience` change the controller; `--overwrite` recomputes existing records instead of resuming.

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

- `compute_aesthetic_score` is a simple image-statistics heuristic, not a learned aesthetic model. Use the LAION aesthetic predictor before reporting final numbers.
- The agent is "ReAct-style": every round has a logged thought and one fixed `generate_image` action, followed by the judge's observation. The LLM does not choose freely among tools.
- `RuleParser` only knows the benchmark vocabulary. Use `LLMParser` (the default when `--llm-model` is set) for real requests.
- Retrieval uses TF-IDF, not dense embeddings. The knowledge base is small and keyword-heavy, but dense retrieval can be swapped in behind `Retriever.retrieve`.
- The Gradio front end is untested in CI. Its rendering helpers are unit-tested.
- The guidelines in `data/kb/guidelines.json` are general prompting advice, not measured results. Measured claims come only from the capability profile.
- The SDXL-Turbo latency study (the paper's optional extension) needs a GPU run; the latency columns are already in `condition_summary`.
- No measured results are included yet. Run the pipeline to produce them.
