"""PromptCraft agent: element-level, judge-driven iteration (paper Sec. 4, contribution 1; Sec. 5).

Per round (ReAct-style: thought -> action -> observation):
  1. retrieve guides / capability notes / past failures for the elements still failing (if RAG is on)
  2. the composer writes a prompt and generation parameters, rewriting only what failed
  3. `generate_image` tool call
  4. the in-loop MLLM judge returns (element, satisfied, reason) for every element
     (+ CLIPScore and aesthetic score when loop metrics are on)
  5. the iteration controller stops when all elements pass, after `max_rounds` (4), or when
     the score has not improved for `patience` (2) consecutive rounds; otherwise only the
     failed elements go back to step 1.
Every round is appended to a JSONL log store. The best round is returned with a
design-language explanation.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .dataset import flatten_checklist
from .generation import clamp_params
from .judge import judge_record
from .llm import raise_if_endpoint_error, usage_delta, usage_of

TURN_SEP = " Then: "  # joins a chat's user turns into one request for the judge


def judge_request(request: str) -> str:
    """What the judge and the explainer are told the user asked for. In a multi-turn chat the earlier turns
    can contradict the later ones ("a blue cup ... Then: now make the cup red"); a small judge then fails a
    plainly red cup. The checklist already holds the merged, current requirements, so say that instead."""
    if TURN_SEP not in request:
        return request
    return ("A multi-turn chat; the latest message was: " + request.split(TURN_SEP)[-1].strip()
            + ". The elements below are the current requirements and override anything said earlier.")
NUM_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def _signature(prompt, negative_prompt, steps, guidance, seed) -> tuple:
    """Everything that determines the generated image (whitespace and case of the prompt ignored)."""
    norm = lambda t: " ".join(str(t or "").lower().split())  # noqa: E731
    return norm(prompt), norm(negative_prompt), steps, guidance, int(seed)


# ------------------------------------------------------------------ composer
COMPOSER_SYSTEM = """You are the prompt-writing agent of PromptCraft, which drives a text-to-image diffusion model.
You work in rounds. Each round you see the element checklist, the target model, retrieved knowledge,
and the previous rounds' prompts with the judge's per-element verdicts.
Rewrite ONLY what is needed to fix the failed elements; keep the wording that made other elements pass.
Use the retrieved model-capability notes to decide what is achievable, and the retrieved past fixes as examples.
Reply with JSON only:
{"thought": "<one or two sentences: why elements failed and what you change>",
 "prompt": "<positive prompt, under 60 words>",
 "negative_prompt": "<comma-separated, may be empty>",
 "steps": <int or null for the model default>,
 "guidance": <float or null for the model default>,
 "change_seed": <true only if the same element failed twice with different wordings>}"""


def _format_rounds(history: list[dict]) -> str:
    if not history:
        return "(none: this is round 1)"
    lines = []
    for r in history:
        lines.append(f"Round {r['round']} prompt: {r['prompt']}")
        if r.get("negative_prompt"):
            lines.append(f"  negative: {r['negative_prompt']}")
        for v in r.get("verdicts", []):
            lines.append(f"  [{'PASS' if v['satisfied'] else 'FAIL'}] {v['element']} ({v['reason']})")
        if r.get("judge_error"):
            lines.append(f"  judge error: {r['judge_error']}")
    return "\n".join(lines)


def _format_context(context: dict) -> str:
    names = {"guide": "Prompt-writing guidelines", "profile": "Model-capability profile",
             "failure": "Past failures and successful rewrites"}
    parts = [f"{names[s]}:\n" + "\n".join(f"- {t}" for t in docs) for s, docs in context.items() if docs]
    return "\n\n".join(parts) or "(retrieval disabled)"


class LLMComposer:
    def __init__(self, llm):
        self.llm = llm
        self.usage = llm.usage

    def compose(self, request: str, checklist: dict, elements: list[dict], model: str, context: dict,
                history: list[dict], base_prompt: str | None = None) -> dict:
        failed = failed_elements(elements, history)
        user = (f"Target model: {model}\nUser request: {request}\n"
                f"Checklist elements:\n" + "\n".join(f"{e['id']}. [{e['kind']}] {e['text']}" for e in elements)
                + f"\n\nElements to fix this round:\n" + "\n".join(f"- {e['text']}" for e in failed)
                + (f"\n\nPrompt from the user's previous turn (edit it, do not start over): {base_prompt}"
                   if base_prompt and not history else "")
                + f"\n\nRetrieved knowledge:\n{_format_context(context)}"
                + f"\n\nPrevious rounds:\n{_format_rounds(history)}")
        return self.llm.complete_json(user, system=COMPOSER_SYSTEM)


class OneShotRewriter:
    """Condition B: a single blind LLM rewrite (Promptist-style), no checklist, judge or retrieval."""

    SYSTEM = ("Rewrite the user's request into one high-quality prompt for the text-to-image model named below. "
              "Keep every requested object, count, color, relation, text and style. "
              'Reply with JSON only: {"prompt": "<under 60 words>", "negative_prompt": "<may be empty>"}')

    def __init__(self, llm):
        self.llm = llm
        self.usage = llm.usage

    def compose(self, request, checklist, elements, model, context, history, base_prompt=None) -> dict:
        return {"thought": "one-shot rewrite",
                **self.llm.complete_json(f"Model: {model}\nRequest: {request}", system=self.SYSTEM)}


class DirectComposer:
    """Condition A as a composer: the user's request, unchanged. Also condition B's fallback."""

    usage = None

    def compose(self, request, checklist, elements, model, context, history, base_prompt=None) -> dict:
        return {"thought": "direct prompt", "prompt": request, "negative_prompt": ""}


def _object_phrase(o: dict, emphasize: bool = False) -> str:
    n, col = o.get("count", 1), (o.get("color") + " ") if o.get("color") else ""
    if n == 1:
        return ("a single " if emphasize else "a ") + col + o["name"]
    num = f"{n} ({NUM_WORDS.get(n, n)})" if emphasize else str(n)
    return f"{'exactly ' if emphasize else ''}{num} {col}{o['name']}s" + (", in a row, evenly spaced" if emphasize else "")


class TemplateComposer:
    """Deterministic rule-based composer. Used offline (mock mode) and as the fallback when the
    LLM composer errors. It ignores retrieved context, so agent conditions C and D coincide with it."""

    usage = None

    def compose(self, request, checklist, elements, model, context, history, base_prompt=None) -> dict:
        failed = {e["id"] for e in failed_elements(elements, history)} if history else set()
        fk = {e["kind"] for e in elements if e["id"] in failed}
        objs = checklist.get("objects", [])
        parts, front, neg = [], [], []
        if checklist.get("style"):
            parts.append(checklist["style"])
        for o in objs:
            emph = bool(history) and (("count" in fk and o.get("count", 1) != 1) or ("color" in fk and o.get("color")))
            (front if emph else parts).append(_object_phrase(o, emph))
        for r in checklist.get("relations", []):
            if "relation" in fk and r["relation"] in ("to the left of", "to the right of"):
                side = "left" if "left" in r["relation"] else "right"
                other = "right" if side == "left" else "left"
                front.append(f"the {r['subject']} on the {side} side of the image, the {r['object']} on the {other} side")
            else:
                parts.append(f"the {r['subject']} {r['relation']} the {r['object']}")
        for t in checklist.get("text", []):
            (front if "text" in fk else parts).append(f'large bold letters reading "{t}"' if "text" in fk
                                                      else f'with the text "{t}"')
        parts += checklist.get("attributes", [])
        if checklist.get("style") and "style" in fk:
            parts.append(checklist["style"])
        if "count" in fk:
            neg.append("extra objects, duplicates")
        if "text" in fk:
            neg.append("misspelled text, gibberish text")
        if "color" in fk:
            neg.append("color bleeding")
        # single-turn request: keep the user's own wording (scene, context) and prepend fixes;
        # multi-turn: earlier turns may contradict later ones, so build from the checklist only
        if TURN_SEP not in request and request.strip():
            fixes = front + ([checklist["style"]] if checklist.get("style") and "style" in fk else [])
            prompt = ", ".join(fixes + [request] + [a for a in checklist.get("attributes", []) if a not in request])
        else:
            prompt = ", ".join(front + parts) or request
        repeat = len(history) >= 2 and failed and failed <= {v["id"] for v in history[-2].get("verdicts", [])
                                                            if not v["satisfied"]}
        return {"thought": f"rewrite failed kinds: {sorted(fk)}" if fk else "initial prompt from checklist",
                "prompt": prompt, "negative_prompt": ", ".join(neg), "steps": None, "guidance": None,
                "change_seed": bool(repeat)}


def failed_elements(elements: list[dict], history: list[dict]) -> list[dict]:
    if not history or not history[-1].get("verdicts"):
        return elements
    bad = {v["id"] for v in history[-1]["verdicts"] if not v["satisfied"]}
    return [e for e in elements if e["id"] in bad]


# ------------------------------------------------------------------ explanation
EXPLAIN_PROMPT = """You are a design assistant. Explain this generated image to a designer in 3-5 sentences:
composition, color, visual hierarchy, and how it serves the request. Then state plainly which checklist
elements are still not satisfied and whether rewriting the prompt is likely to fix them or whether it is a
model limitation (see the capability notes).
Request: {request}
Element results:
{results}
Capability notes:
{notes}"""


class LLMExplainer:
    def __init__(self, vision_llm):
        self.llm = vision_llm
        self.usage = vision_llm.usage

    def explain(self, request: str, best: dict, notes: list[str]) -> str:
        results = "\n".join(f"- [{'PASS' if v['satisfied'] else 'FAIL'}] {v['element']}"
                            for v in best.get("verdicts", []))
        return self.llm.complete(EXPLAIN_PROMPT.format(request=request, results=results or "(not judged)",
                                                       notes="\n".join(notes) or "(none)"),
                                 image_path=best["image_path"])


class TemplateExplainer:
    usage = None

    def explain(self, request: str, best: dict, notes: list[str]) -> str:
        vs = best.get("verdicts", [])
        ok = [v["element"] for v in vs if v["satisfied"]]
        bad = [v for v in vs if not v["satisfied"]]
        lines = [f"{len(ok)}/{len(vs)} elements pass in round {best['round']}."]
        if bad:
            lines.append("Not yet satisfied: " + "; ".join(f"{v['element']} ({v['reason']})" for v in bad) + ".")
            hard = [n for n in notes if any(v["kind"] in n.lower() for v in bad)]
            if hard:
                lines.append("Relevant capability notes for this model: " + " ".join(hard[:2]))
        return " ".join(lines)


# ------------------------------------------------------------------ log store
class LogStore:
    """Append-only JSONL: per-round prompt, parameters, seed, image path and scores (reproducibility)."""

    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, row: dict) -> None:
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ controller
@dataclass
class AgentConfig:
    model: str = "sdxl"
    max_rounds: int = 4
    patience: int = 2
    use_rag: bool = True
    clamp_params: bool = True  # tool-side guardrail on steps / CFG / negative prompt (see generation.clamp_params)
    repeat_guard: bool = True  # an action identical to an earlier round gets a fresh seed
    loop_metrics: bool = False  # CLIPScore + aesthetic per round (slower; CLIP is the tie-breaker)
    explain: bool = True
    retrieval_k: dict = field(default_factory=dict)


class PromptCraftAgent:
    def __init__(self, composer, generator, judge=None, retriever=None, explainer=None,
                 config: AgentConfig | None = None, log_store: LogStore | None = None,
                 fallback_composer=None, capability_notes: list[str] | None = None):
        self.composer, self.generator, self.judge = composer, generator, judge
        self.retriever, self.explainer = retriever, explainer
        self.config = config or AgentConfig()
        self.log = log_store or LogStore(None)
        self.fallback = fallback_composer or TemplateComposer()
        self.capability_notes = capability_notes or []

    def _usage(self) -> dict:
        return {"composer": usage_of(self.composer), "judge": usage_of(self.judge),
                "explainer": usage_of(self.explainer)}

    def run(self, request: str, checklist: dict, seed: int, out_dir: str | Path, run_id: str,
            source_prompt_id=None, base_prompt: str | None = None, on_round=None) -> dict:
        """`on_round(round_dict)` is called after each round is judged (used to stream progress to the UI)."""
        cfg = self.config
        elements = flatten_checklist(checklist)
        u0, t0 = self._usage(), time.time()
        rounds: list[dict] = []
        best, best_score, stale, stop = None, None, 0, "max_rounds"
        cur_seed = int(seed)
        for k in range(1, cfg.max_rounds + 1):
            todo = failed_elements(elements, rounds)
            context = (self.retriever.retrieve(todo, cfg.model, cfg.retrieval_k, exclude_prompt_id=source_prompt_id)
                       if cfg.use_rag and self.retriever else {})
            try:
                action = self.composer.compose(request, checklist, elements, cfg.model, context, rounds, base_prompt)
                if not str(action.get("prompt") or "").strip():
                    raise ValueError("composer returned no prompt")
                composer_error = None
            except Exception as exc:  # bad JSON: fall back, but record it; a dead server stops the run
                raise_if_endpoint_error(exc)
                action = self.fallback.compose(request, checklist, elements, cfg.model, context, rounds, base_prompt)
                composer_error = f"{type(exc).__name__}: {exc}"
            if action.get("change_seed") and rounds:
                cur_seed += 1000
            path = Path(out_dir) / f"{run_id}_r{k}.png"
            requested = {"steps": action.get("steps"), "guidance": action.get("guidance"),
                         "negative_prompt": str(action.get("negative_prompt") or "")}
            applied = (clamp_params(cfg.model, **requested) if cfg.clamp_params
                       else {**requested, "clamped": False})
            # Generation is deterministic: an action identical to an earlier round would only reproduce its
            # image. Move to a fresh seed so that every round is a new sample.
            repeated = False
            if cfg.repeat_guard:
                seen = {_signature(r["prompt"], r["negative_prompt"], r["steps"], r["guidance"], r["seed"])
                        for r in rounds}
                while _signature(action["prompt"], applied["negative_prompt"], applied["steps"],
                                 applied["guidance"], cur_seed) in seen:
                    cur_seed += 1000
                    repeated = True
            rnd = {"round": k, "thought": action.get("thought", ""), "prompt": str(action["prompt"]),
                   "negative_prompt": applied["negative_prompt"],
                   "steps": applied["steps"], "guidance": applied["guidance"], "seed": cur_seed,
                   "requested": requested, "params_clamped": applied["clamped"], "repeat_reseeded": repeated,
                   "model": cfg.model, "image_path": str(path), "retrieved": context,
                   "composer_error": composer_error}
            rnd["gen_latency_s"] = self.generator.generate(
                rnd["prompt"], path, model=cfg.model, seed=cur_seed, negative_prompt=rnd["negative_prompt"],
                steps=rnd["steps"], guidance=rnd["guidance"])
            if self.judge is not None:
                rnd.update(judge_record({"prompt": judge_request(request), "elements": elements, "image_path": str(path)}, self.judge))
            if cfg.loop_metrics:
                from .metrics import compute_aesthetic_score, compute_clip_score

                rnd["clip_score"] = compute_clip_score(request, path)
                rnd["aesthetic_score"] = compute_aesthetic_score(path)
            rounds.append(rnd)
            self.log.append({"run_id": run_id, "request": request, **rnd})
            if on_round is not None:
                on_round(rnd)

            if self.judge is None:  # condition B: no feedback signal, single shot
                best, stop = rnd, "single_shot"
                break
            score = (rnd.get("element_pass_rate") or 0.0, rnd.get("clip_score") or 0.0)
            if best_score is None or score > best_score:
                best, best_score, stale = rnd, score, 0
            else:
                stale += 1
            if rnd.get("all_pass"):
                stop = "all_pass"
                break
            if stale >= cfg.patience:
                stop = "no_improvement"
                break

        explanation = None
        if cfg.explain and self.explainer is not None:
            try:
                explanation = self.explainer.explain(judge_request(request), best, self.capability_notes)
            except Exception as exc:
                explanation = f"(explanation unavailable: {type(exc).__name__})"
        u1 = self._usage()
        return {"request": request, "checklist": checklist, "elements": elements, "rounds": rounds,
                "best_round": best["round"], "final_image": best["image_path"], "final_prompt": best["prompt"],
                "stop_reason": stop, "n_rounds": len(rounds), "wall_latency_s": round(time.time() - t0, 3),
                "gen_latency_s": round(sum(r["gen_latency_s"] or 0 for r in rounds), 3),
                "usage": {k: usage_delta(u0[k], u1[k]) for k in u1}, "explanation": explanation}


# ------------------------------------------------------------------ chat session
class ChatSession:
    """Multi-turn state: each user message re-enters at the parser and edits the checklist."""

    def __init__(self, parser, agent: PromptCraftAgent, out_dir: str | Path, seed: int = 42):
        self.parser, self.agent, self.out_dir, self.seed = parser, agent, Path(out_dir), seed
        self.history: list[str] = []
        self.checklist: dict | None = None
        self.results: list[dict] = []

    @property
    def request(self) -> str:
        return TURN_SEP.join(self.history)

    def send(self, message: str, on_round=None) -> dict:
        self.history.append(message)
        try:
            self.checklist = self.parser.parse(self.history, self.checklist)
        except Exception:
            from .req_parser import RuleParser

            self.checklist = RuleParser().parse(self.history, self.checklist)
        return self._run(on_round)

    def regenerate(self, on_round=None) -> dict:
        if not self.history:
            raise ValueError("nothing to regenerate yet")
        self.seed += 1
        return self._run(on_round)

    def _run(self, on_round=None) -> dict:
        base = self.results[-1]["final_prompt"] if self.results else None
        res = self.agent.run(self.request, self.checklist, self.seed, self.out_dir,
                             run_id=f"turn{len(self.results) + 1:02d}", base_prompt=base, on_round=on_round)
        self.results.append(res)
        return res
