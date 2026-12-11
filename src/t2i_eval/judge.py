"""Element-level multimodal judge (paper Sec. 4, contributions 1 and 4).

The judge returns one (element, satisfied, reason) record per checklist element.
The judge used for the final evaluation must differ from the one used inside the
PromptCraft loop; `process_judge_batch` enforces this.
"""
from __future__ import annotations

import json
import re

from .llm import Usage, parse_json, raise_if_endpoint_error


def build_judge_prompt(prompt: str, elements: list[dict]) -> str:
    items = "\n".join(f"{e['id']}. {e['text']}" for e in elements)
    return (
        "You are a strict evaluator of a text-to-image result. Look at the image and check each element.\n"
        f"Original prompt: {prompt}\n\nElements:\n{items}\n\n"
        'Reply with JSON only: {"verdicts": [{"id": <int>, "satisfied": true|false, "reason": "<short>"}], '
        '"overall_quality": <1-5 integer, visual quality only>}'
    )


class OpenAIVisionJudge:
    """Judge backed by any OpenAI-compatible vision chat endpoint (reads OPENAI_API_KEY)."""

    def __init__(self, model: str, base_url: str | None = None):
        from .llm import OpenAIChat

        self.name = model
        self._chat = OpenAIChat(model, base_url)
        self.usage = self._chat.usage

    def generate(self, prompt: str, image_path: str) -> str:
        return self._chat.complete(prompt, image_path=image_path)


class MockJudge:
    """Deterministic fake judge for smoke-testing the pipeline offline.

    Its scores are meaningless: never use them for results. Records are tagged with its name
    ('mock' by default; the offline agent loop uses 'mock-loop' so judge separation still holds).
    """

    def __init__(self, name: str = "mock"):
        self.name = name
        self.usage = Usage()

    def generate(self, prompt: str, image_path: str) -> str:
        self.usage.calls += 1
        ids = [int(x) for x in re.findall(r"^(\d+)\. ", prompt, re.M)]
        h = sum(map(ord, image_path + self.name))
        verdicts = [{"id": i, "satisfied": (h + i) % 3 != 0, "reason": "mock"} for i in ids]
        return json.dumps({"verdicts": verdicts, "overall_quality": 1 + h % 5})


def judge_record(record: dict, client) -> dict:
    name = getattr(client, "name", "unknown")
    try:
        raw = client.generate(build_judge_prompt(record["prompt"], record["elements"]), record["image_path"])
        parsed = parse_json(raw)
        parsed.get("verdicts", [])
    except Exception as exc:  # malformed JSON: record it, never invent scores; a dead server stops the run
        raise_if_endpoint_error(exc)
        return {"verdicts": [], "element_pass_rate": None, "all_pass": None,
                "judge_overall_quality": None, "judge_name": name,
                "judge_error": f"{type(exc).__name__}: {exc}"}
    by_id = {int(v["id"]): v for v in parsed.get("verdicts", [])}
    verdicts = []
    for el in record["elements"]:
        v = by_id.get(el["id"])
        verdicts.append({"id": el["id"], "kind": el["kind"], "element": el["text"],
                         "count": el.get("count"),
                         "satisfied": bool(v["satisfied"]) if v else False,
                         "reason": v.get("reason", "") if v else "missing from judge output"})
    n = max(len(verdicts), 1)
    return {"verdicts": verdicts,
            "element_pass_rate": sum(v["satisfied"] for v in verdicts) / n,
            "all_pass": all(v["satisfied"] for v in verdicts),
            "judge_overall_quality": parsed.get("overall_quality"),
            "judge_name": name}


def process_judge_batch(records: list[dict], client, loop_judge_name: str | None = None,
                        skip_done: bool = False) -> list[dict]:
    """Score every record with the evaluation judge.

    Raises if the evaluation judge equals the in-loop judge, given either explicitly or
    recorded on an agent record (`loop_judge_name`). With `skip_done`, records already
    scored by this judge without error are kept as they are (resume).
    """
    name = getattr(client, "name", None)
    used_in_loop = {loop_judge_name} | {r.get("loop_judge_name") for r in records}
    if name in used_in_loop - {None}:
        raise ValueError(f"Evaluation judge must differ from the in-loop judge (both are '{name}').")
    out = []
    for r in records:
        done = r.get("judge_name") == name and not r.get("judge_error") and r.get("verdicts")
        out.append(r if skip_done and done else {**r, **judge_record(r, client)})
    return out
