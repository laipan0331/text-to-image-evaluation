"""PromptCraft: evaluation-driven agentic chatbot for T2I creation, plus its offline benchmark.

Benchmark: dataset, generation, metrics, judge, human_eval, analysis.
Agent:     req_parser, knowledge (RAG), agent (controller, log store, chat session), conditions, app.
"""

from .dataset import CATEGORIES, build_prompt_bank, flatten_checklist

__all__ = ["CATEGORIES", "build_prompt_bank", "flatten_checklist"]
