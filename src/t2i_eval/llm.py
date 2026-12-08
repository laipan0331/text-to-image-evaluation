"""Shared LLM client (OpenAI-compatible chat, optional image) with token/call accounting.

Used by the requirement parser, the agent's prompt composer, the design explainer and
the MLLM judge. Usage counters feed the "rounds, latency, and cost" columns of Phase 2.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def add(self, resp_usage) -> None:
        self.calls += 1
        if resp_usage is not None:
            self.prompt_tokens += getattr(resp_usage, "prompt_tokens", 0) or 0
            self.completion_tokens += getattr(resp_usage, "completion_tokens", 0) or 0

    def snapshot(self) -> dict:
        return asdict(self)


def usage_delta(before: dict, after: dict) -> dict:
    return {k: after[k] - before[k] for k in after}


def usage_of(obj) -> dict:
    u = getattr(obj, "usage", None)
    return u.snapshot() if u is not None else Usage().snapshot()


def parse_json(text: str) -> dict:
    """Extract the first JSON object from a model reply (tolerates prose and code fences)."""
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0) if m else text)


def image_data_url(image_path: str | Path) -> str:
    mime = mimetypes.guess_type(str(image_path))[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(Path(image_path).read_bytes()).decode()}"


class OpenAIChat:
    """Any OpenAI-compatible chat endpoint (reads OPENAI_API_KEY / OPENAI_BASE_URL)."""

    def __init__(self, model: str, base_url: str | None = None, temperature: float = 0.0):
        from openai import OpenAI

        self.name = model
        self.temperature = temperature
        self.client = OpenAI(base_url=base_url or os.environ.get("OPENAI_BASE_URL"))
        self.usage = Usage()

    def complete(self, user: str, system: str | None = None, image_path: str | None = None) -> str:
        content: list[dict] | str = user
        if image_path is not None:
            content = [{"type": "text", "text": user},
                       {"type": "image_url", "image_url": {"url": image_data_url(image_path)}}]
        messages = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": content}]
        resp = self.client.chat.completions.create(model=self.name, temperature=self.temperature,
                                                   messages=messages)
        self.usage.add(getattr(resp, "usage", None))
        return resp.choices[0].message.content or ""

    def complete_json(self, user: str, system: str | None = None, image_path: str | None = None) -> dict:
        return parse_json(self.complete(user, system, image_path))
