"""Staged CLI. Result stages read/write outputs/records.json, merging by (condition, model, prompt_id).

Benchmark (condition A) and capability profile:
    python -m t2i_eval bank
    python -m t2i_eval generate --models sdxl sdxl-turbo
    python -m t2i_eval metrics
    python -m t2i_eval judge --judge-model <eval judge> --loop-judge-model <in-loop judge>
    python -m t2i_eval analyze                       # also writes outputs/capability_profile.json

Agent conditions B/C/D, knowledge base, human evaluation:
    python -m t2i_eval agent-run --conditions B C D --models sdxl --llm-model <llm> --loop-judge-model <judge>
    python -m t2i_eval kb-build                      # failure cases for the retriever
    python -m t2i_eval human-export
    python -m t2i_eval analyze --human-sheets outputs/human/annotator_1.csv outputs/human/annotator_2.csv

Interactive PromptCraft:
    python -m t2i_eval chat --llm-model <llm> --loop-judge-model <judge>     # terminal
    python -m t2i_eval app  --llm-model <llm> --loop-judge-model <judge>     # Gradio front end
Add --mock to any agent stage to run fully offline with stand-in components (smoke test only).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .dataset import build_prompt_bank, load_json, record_key, save_json, upsert_records

STAGES = ["bank", "generate", "agent-run", "metrics", "judge", "kb-build", "human-export", "analyze", "chat", "app",
          "reset"]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PromptCraft: T2I benchmark and evaluation-driven agent")
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--prompt-bank", default="data/prompt_bank.json")
    p.add_argument("--models", nargs="+", default=["sdxl", "sdxl-turbo"])
    p.add_argument("--num-per-category", type=int, default=30)
    p.add_argument("--judge-model", default=None, help="evaluation judge ('mock' for a smoke test)")
    p.add_argument("--loop-judge-model", default=None, help="judge used inside the agent loop; must differ")
    p.add_argument("--human-sheets", nargs="*", default=[])
    p.add_argument("--n-annotators", type=int, default=2)
    g = p.add_argument_group("agent")
    g.add_argument("--conditions", nargs="+", default=["B", "C", "D"], choices=["B", "C", "D"])
    g.add_argument("--llm-model", default=None, help="agent / parser / rewrite LLM (OpenAI-compatible)")
    g.add_argument("--max-rounds", type=int, default=4)
    g.add_argument("--patience", type=int, default=2)
    g.add_argument("--loop-metrics", action="store_true", help="compute CLIPScore/aesthetic every round")
    g.add_argument("--no-clamp", action="store_true",
                   help="ablation: pass the agent's steps / CFG / negative prompt to the model unchecked")
    g.add_argument("--no-repeat-guard", action="store_true",
                   help="ablation: let a round repeat an earlier round's prompt, settings and seed")
    g.add_argument("--limit", type=int, default=None, help="only the first N prompts per category")
    g.add_argument("--mock", action="store_true", help="offline stand-ins for LLM, generator and judges")
    g.add_argument("--guides", default="data/kb/guidelines.json")
    g.add_argument("--overwrite", action="store_true", help="recompute records that already exist")
    e = p.add_argument_group("endpoints (OpenAI-compatible; default: role env var, then OPENAI_BASE_URL)")
    e.add_argument("--llm-base-url", default=None, help="env PROMPTCRAFT_LLM_BASE_URL")
    e.add_argument("--loop-judge-base-url", default=None, help="env PROMPTCRAFT_LOOP_JUDGE_BASE_URL")
    e.add_argument("--judge-base-url", default=None, help="env PROMPTCRAFT_JUDGE_BASE_URL")
    w = p.add_argument_group("app")
    w.add_argument("--port", type=int, default=7860)
    w.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to reach the app on a GPU node")
    w.add_argument("--share", action="store_true", help="also create a public Gradio link")
    p.add_argument("--aesthetic", choices=["laion", "heuristic"], default="laion",
                   help="aesthetic scorer for the metrics stage (laion = LAION aesthetic predictor v2)")
    return p


def _subset(bank: list[dict], limit: int | None) -> list[dict]:
    if not limit:
        return bank
    seen: dict[str, int] = {}
    out = []
    for b in bank:
        seen[b["category"]] = seen.get(b["category"], 0) + 1
        if seen[b["category"]] <= limit:
            out.append(b)
    return out


def _session_factory(a, out: Path):
    """Build a ChatSession for the chat/app stages (condition C: full agent with RAG)."""
    from datetime import datetime

    from .agent import ChatSession
    from .conditions import build_agent
    from .req_parser import LLMParser, RuleParser

    from .generation import DiffusersGenerator, MockGenerator

    generator = MockGenerator() if a.mock else DiffusersGenerator()  # shared: SDXL is loaded once

    def make():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        agent = build_agent("C", a.models[0], llm_model=a.llm_model, loop_judge_model=a.loop_judge_model,
                            mock=a.mock, generator=generator, guides=a.guides,
                            llm_base_url=a.llm_base_url, loop_judge_base_url=a.loop_judge_base_url, clamp_params=not a.no_clamp,
                            profile_path=out / "capability_profile.json",
                            failures_path=out / "kb" / "failure_cases.json",
                            log_path=out / "logs" / f"chat-{stamp}.jsonl", max_rounds=a.max_rounds,
                            patience=a.patience, loop_metrics=a.loop_metrics, explain=True)
        if a.mock:
            parser = RuleParser()
        else:
            from .llm import OpenAIChat, resolve_base_url

            parser = LLMParser(OpenAIChat(a.llm_model, resolve_base_url("llm", a.llm_base_url)))
        return ChatSession(parser, agent, out / "chat" / stamp)
    return make


def main(argv=None):
    p = _parser()
    a = p.parse_args(argv)
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    records_path = out / "records.json"

    def load_records() -> list[dict]:
        return load_json(records_path) if records_path.exists() else []

    if a.stage == "bank":
        bank = build_prompt_bank(a.num_per_category, a.prompt_bank)
        print(f"Wrote {len(bank)} prompts to {a.prompt_bank}")
        return

    if a.stage == "generate":
        from .generation import generate_images

        bank = _subset(load_json(a.prompt_bank), a.limit)
        existing = {record_key(r): r for r in load_records()}
        rows = []
        for m in a.models:
            for r in generate_images(bank, m, out / "images"):
                r = {**r, "condition": "A"}
                old = existing.get(record_key(r))
                # image reused from disk: keep its earlier latency and scores; freshly generated: start clean
                rows.append(old if r["latency_s"] is None and old and old["image_path"] == r["image_path"] else r)
        save_json(records_path, upsert_records(list(existing.values()), rows))
        print(f"Generated {len(rows)} condition-A images.")
        return

    if a.stage == "agent-run":
        from .conditions import build_agent, run_condition

        bank = _subset(load_json(a.prompt_bank), a.limit)
        records = load_records()
        done = set() if a.overwrite else {record_key(r) for r in records}

        def save(rec):  # incremental, so an interrupted run resumes where it stopped
            nonlocal records
            records = upsert_records(records, [rec])
            save_json(records_path, records)

        from .generation import DiffusersGenerator, MockGenerator

        generator = MockGenerator() if a.mock else DiffusersGenerator()  # pipelines reused across conditions
        for cond in a.conditions:
            for m in a.models:
                try:
                    agent = build_agent(cond, m, llm_model=a.llm_model, loop_judge_model=a.loop_judge_model,
                                        mock=a.mock, generator=generator, guides=a.guides,
                                        llm_base_url=a.llm_base_url, loop_judge_base_url=a.loop_judge_base_url,
                                        clamp_params=not a.no_clamp, repeat_guard=not a.no_repeat_guard,
                                        profile_path=out / "capability_profile.json",
                                        failures_path=out / "kb" / "failure_cases.json",
                                        log_path=out / "logs" / f"agent-{cond}-{m}.jsonl",
                                        max_rounds=a.max_rounds, patience=a.patience, loop_metrics=a.loop_metrics)
                except ValueError as exc:
                    p.error(str(exc))
                if cond == "C" and not (out / "capability_profile.json").exists():
                    print("warning: no capability_profile.json yet; run `generate`, `judge` and `analyze` "
                          "on condition A first so condition C retrieves the model profile.")
                rows = run_condition(bank, cond, m, agent, out / "images", done, on_record=save)
                print(f"{cond}/{m}: {len(rows)} prompts run")
        return

    records = load_records()

    if a.stage == "reset":  # drop the agent conditions' records (e.g. after an infrastructure fault) to rerun them
        keep = [r for r in records if r.get("condition", "A") not in a.conditions]
        save_json(records_path, keep)
        kb = out / "kb" / "failure_cases.json"
        if kb.exists():
            kb.unlink()
        print(f"Removed {len(records) - len(keep)} records of conditions {' '.join(a.conditions)}; "
              f"kept {len(keep)}. Cleared the failure-case library.")
        return

    if a.stage == "metrics":
        from .metrics import compute_metrics_for_records

        todo = [r for r in records if a.overwrite or r.get("clip_score") is None
                or r.get("aesthetic_model") != a.aesthetic]
        save_json(records_path, upsert_records(records, compute_metrics_for_records(todo, a.aesthetic)))
        print(f"Scored {len(todo)} records.")
    elif a.stage == "judge":
        from .judge import MockJudge, OpenAIVisionJudge, process_judge_batch

        if not a.judge_model:
            p.error("--judge-model is required for the judge stage (use 'mock' for a smoke test only)")
        from .llm import resolve_base_url

        client = (MockJudge(a.judge_model) if a.judge_model.startswith("mock")
                  else OpenAIVisionJudge(a.judge_model, resolve_base_url("judge", a.judge_base_url)))
        judged = list(records)
        for i in range(0, len(judged), 50):  # save every 50 records so a killed job loses little work
            try:
                judged[i:i + 50] = process_judge_batch(judged[i:i + 50], client, a.loop_judge_model,
                                                       skip_done=not a.overwrite)
            except ValueError as exc:
                p.error(str(exc))
            save_json(records_path, judged)
        n_err = sum(1 for r in judged if r.get("judge_error"))
        print(f"Judged {len(judged)} records with {client.name} ({n_err} judge errors).")
    elif a.stage == "kb-build":
        from .knowledge import harvest_failure_cases

        cases = harvest_failure_cases([r for r in records if r.get("rounds")])
        save_json(out / "kb" / "failure_cases.json", cases)
        print(f"Wrote {len(cases)} failure cases to {out / 'kb' / 'failure_cases.json'}")
    elif a.stage == "human-export":
        from .human_eval import export_annotation_sheets

        export_annotation_sheets(records, out / "human", a.n_annotators)
        print(f"Sheets written to {out / 'human'}")
    elif a.stage == "analyze":
        from .analysis import (capability_profile, category_table, condition_summary, disagreement_cases,
                               metric_human_correlation, paired_gain_vs_baseline)
        from .human_eval import agreement_report, load_ratings

        result = {"condition_summary": condition_summary(records),
                  "gain_vs_A": paired_gain_vs_baseline(records, "A"),
                  "category_table": category_table(records)}
        (out / "capability_profile.json").write_text(
            json.dumps(capability_profile(records), indent=2), encoding="utf-8")
        if a.human_sheets:
            sheets = [load_ratings(s) for s in a.human_sheets]
            ids = set().union(*sheets)
            mean = {i: {d: sum(s[i][d] for s in sheets if i in s) / sum(i in s for s in sheets)
                        for d in next(s[i] for s in sheets if i in s)} for i in ids}
            with open(out / "human" / "annotation_key.csv", newline="", encoding="utf-8") as f:
                key = {r["item_id"]: r for r in csv.DictReader(f)}
            result["agreement"] = agreement_report(a.human_sheets)
            result["metric_human_spearman"] = metric_human_correlation(records, mean, key)
            result["disagreement_cases"] = {m: disagreement_cases(records, mean, key, metric=m)
                                            for m in ["clip_score", "aesthetic_score", "element_pass_rate"]}
        (out / "analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Wrote analysis.json and capability_profile.json to {out}")
    elif a.stage == "chat":
        _check_agent_args(p, a)
        _chat_repl(_session_factory(a, out)())
    elif a.stage == "app":
        _check_agent_args(p, a)
        from .app import launch

        launch(_session_factory(a, out), port=a.port, host=a.host, share=a.share)


def _check_agent_args(p, a) -> None:
    if not a.mock and not (a.llm_model and a.loop_judge_model):
        p.error("--llm-model and --loop-judge-model are required (or use --mock)")


def _chat_repl(session) -> None:
    print("PromptCraft chat. Describe an image; send edits as follow-up messages. "
          "Commands: /regen, /quit")
    while True:
        try:
            msg = input("you> ").strip()
        except EOFError:
            break
        if not msg:
            continue
        if msg == "/quit":
            break
        res = session.regenerate() if msg == "/regen" else session.send(msg)
        print(f"checklist: {json.dumps(session.checklist, ensure_ascii=False)}")
        for r in res["rounds"]:
            print(f"  round {r['round']}: pass {r.get('element_pass_rate')}  prompt: {r['prompt']}")
        print(f"final ({res['stop_reason']}): {res['final_image']}")
        if res.get("explanation"):
            print(f"design note: {res['explanation']}")


if __name__ == "__main__":
    main()
