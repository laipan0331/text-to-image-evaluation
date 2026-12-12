"""Phase 2 conditions on the benchmark (paper Sec. 5, "Planned evaluation").

  A  direct prompt               -> `generate` stage (generation.generate_images)
  B  one-shot LLM rewrite        -> OneShotRewriter, 1 round, no judge, no retrieval
  C  full agent with RAG         -> PromptCraftAgent(use_rag=True)
  D  agent without RAG           -> PromptCraftAgent(use_rag=False)

All conditions start from the prompt's fixed seed. Final images are later scored by the
*evaluation* judge against the original prompt and checklist (`judge` stage); the in-loop
judge's name is stored on each record so the two can never be the same model.
"""
from __future__ import annotations

import json
from pathlib import Path

from .agent import (AgentConfig, DirectComposer, LLMComposer, LLMExplainer, LogStore, OneShotRewriter,
                    PromptCraftAgent, TemplateComposer, TemplateExplainer)
from .knowledge import DEFAULT_GUIDES, Retriever
from .llm import resolve_base_url

AGENT_CONDITIONS = ["B", "C", "D"]


def profile_notes(profile_path, model: str) -> list[str]:
    p = Path(profile_path) if profile_path else None
    if not p or not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8")).get(model, {}).get("notes", [])


def build_agent(condition: str, model: str, *, llm_model: str | None = None, loop_judge_model: str | None = None,
                mock: bool = False, generator=None, guides=DEFAULT_GUIDES, profile_path=None, failures_path=None,
                log_path=None, max_rounds: int = 4, patience: int = 2, loop_metrics: bool = False,
                explain: bool = False, llm_base_url: str | None = None,
                loop_judge_base_url: str | None = None, clamp_params: bool = True,
                repeat_guard: bool = True) -> PromptCraftAgent:
    """Wire up one condition. `mock=True` uses only offline stand-ins (pipeline smoke test).

    Pass a shared `generator` when building several agents in one process (e.g. one per chat
    session), so the diffusion pipelines are loaded onto the GPU only once.
    """
    from .generation import DiffusersGenerator, MockGenerator
    from .judge import MockJudge, OpenAIVisionJudge

    if condition not in AGENT_CONDITIONS:
        raise ValueError(f"condition must be one of {AGENT_CONDITIONS} (A is the `generate` stage)")
    if not mock and not llm_model:
        raise ValueError("--llm-model is required unless --mock")
    if condition != "B" and not mock and not loop_judge_model:
        raise ValueError("--loop-judge-model is required for conditions C and D unless --mock")
    generator = generator or (MockGenerator() if mock else DiffusersGenerator())
    llm = None if mock else _chat(llm_model, resolve_base_url("llm", llm_base_url))

    if condition == "B":
        composer = DirectComposer() if mock else OneShotRewriter(llm)
        return PromptCraftAgent(composer, generator, judge=None, fallback_composer=DirectComposer(),
                                config=AgentConfig(model=model, max_rounds=1, use_rag=False, explain=False),
                                log_store=LogStore(log_path))

    loop_url = resolve_base_url("loop_judge", loop_judge_base_url)
    judge = MockJudge("mock-loop") if mock else OpenAIVisionJudge(loop_judge_model, loop_url)
    use_rag = condition == "C"
    retriever = Retriever.from_paths(guides, profile_path, failures_path) if use_rag else None
    composer = TemplateComposer() if mock else LLMComposer(llm)
    explainer = (TemplateExplainer() if mock else LLMExplainer(_chat(loop_judge_model, loop_url))) if explain else None
    cfg = AgentConfig(model=model, max_rounds=max_rounds, patience=patience, use_rag=use_rag,
                      loop_metrics=loop_metrics, explain=explain, clamp_params=clamp_params,
                      repeat_guard=repeat_guard)
    return PromptCraftAgent(composer, generator, judge=judge, retriever=retriever, explainer=explainer,
                            config=cfg, log_store=LogStore(log_path),
                            capability_notes=profile_notes(profile_path, model) if use_rag else [])


def _chat(model, base_url=None):
    from .llm import OpenAIChat

    return OpenAIChat(model, base_url)


def run_condition(bank: list[dict], condition: str, model: str, agent: PromptCraftAgent, image_dir: str | Path,
                  done: set | None = None, on_record=None) -> list[dict]:
    """Run one condition over the bank. `done` holds (condition, model, prompt_id) keys to skip (resume);
    `on_record` is called after each prompt so progress is saved incrementally."""
    out_dir = Path(image_dir) / condition / model
    rows = []
    for item in bank:
        if done and (condition, model, item["prompt_id"]) in done:
            continue
        res = agent.run(item["prompt"], item["checklist"], item["seed"], out_dir,
                        run_id=f"{item['prompt_id']:04d}", source_prompt_id=item["prompt_id"])
        usage = res["usage"]
        rec = {**item, "condition": condition, "model": model, "image_path": res["final_image"],
               "final_prompt": res["final_prompt"], "n_rounds": res["n_rounds"], "best_round": res["best_round"],
               "stop_reason": res["stop_reason"], "latency_s": res["wall_latency_s"],
               "gen_latency_s": res["gen_latency_s"],
               "llm_calls": sum(u["calls"] for u in usage.values()),
               "llm_tokens": sum(u["prompt_tokens"] + u["completion_tokens"] for u in usage.values()),
               "usage": usage, "loop_judge_name": getattr(agent.judge, "name", None),
               "loop_pass_rate": res["rounds"][res["best_round"] - 1].get("element_pass_rate"),
               "rounds": [{k: v for k, v in r.items() if k != "retrieved"} for r in res["rounds"]]}
        rows.append(rec)
        if on_record:
            on_record(rec)
    return rows
