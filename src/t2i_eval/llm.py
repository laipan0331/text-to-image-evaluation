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


class EndpointError(RuntimeError):
    """The LLM/judge server is unreachable, or serves a different model: an infrastructure fault.

    Unlike a malformed reply, this must stop the run instead of being recorded as a failed round,
    otherwise a broken server silently turns the agent into its template fallback.
    """


def raise_if_endpoint_error(exc: BaseException) -> None:
    try:
        import openai
    except ImportError:  # pragma: no cover
        return
    fatal = (openai.APIConnectionError, openai.NotFoundError, openai.AuthenticationError,
             openai.PermissionDeniedError)
    if isinstance(exc, fatal) or (isinstance(exc, openai.APIStatusError) and exc.status_code >= 500):
        raise EndpointError(f"{type(exc).__name__}: {exc}") from exc


def parse_json(text: str) -> dict:
    """Extract the first JSON object from a model reply (tolerates prose and code fences)."""
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0) if m else text)


IMAGE_MAX_SIDE = 768  # SDXL renders 1024x1024; downscaling keeps vision-token cost and latency low


def image_data_url(image_path: str | Path, max_side: int | None = IMAGE_MAX_SIDE) -> str:
    path = Path(image_path)
    if max_side:
        from io import BytesIO

        from PIL import Image

        img = Image.open(path).convert("RGB")
        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side))
        buf = BytesIO()
        img.save(buf, format="PNG")
        return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


# Each role can live on its own server (e.g. two vLLM processes on a GPU node).
ROLE_BASE_URL_ENV = {"llm": "PROMPTCRAFT_LLM_BASE_URL", "loop_judge": "PROMPTCRAFT_LOOP_JUDGE_BASE_URL",
                     "judge": "PROMPTCRAFT_JUDGE_BASE_URL"}


def resolve_base_url(role: str | None = None, explicit: str | None = None) -> str | None:
    """explicit flag > role-specific env var > OPENAI_BASE_URL > OpenAI's default."""
    return (explicit or (os.environ.get(ROLE_BASE_URL_ENV[role]) if role else None)
            or os.environ.get("OPENAI_BASE_URL") or None)


class OpenAIChat:
    """Any OpenAI-compatible chat endpoint: OpenAI, OpenRouter, or a self-hosted vLLM server.

    Reads OPENAI_API_KEY; a self-hosted server without auth gets the placeholder key "EMPTY".
    """

    def __init__(self, model: str, base_url: str | None = None, temperature: float = 0.0,
                 max_tokens: int | None = 1024, timeout: float = 180.0):
        from openai import OpenAI

        self.name = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        base_url = base_url or os.environ.get("OPENAI_BASE_URL") or None
        api_key = os.environ.get("OPENAI_API_KEY") or ("EMPTY" if base_url else None)
        kwargs = {}
        if base_url and any(h in base_url for h in ("://127.0.0.1", "://localhost")):
            # a self-hosted server on this node: never route through an HTTP proxy (cluster nodes set one)
            from openai import DefaultHttpxClient

            kwargs["http_client"] = DefaultHttpxClient(trust_env=False, timeout=timeout)
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=3, **kwargs)
        self.usage = Usage()

    def complete(self, user: str, system: str | None = None, image_path: str | None = None) -> str:
        content: list[dict] | str = user
        if image_path is not None:
            content = [{"type": "text", "text": user},
                       {"type": "image_url", "image_url": {"url": image_data_url(image_path)}}]
        messages = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": content}]
        kwargs = {"max_tokens": self.max_tokens} if self.max_tokens else {}
        resp = self.client.chat.completions.create(model=self.name, temperature=self.temperature,
                                                   messages=messages, **kwargs)
        self.usage.add(getattr(resp, "usage", None))
        return resp.choices[0].message.content or ""

    def complete_json(self, user: str, system: str | None = None, image_path: str | None = None) -> dict:
        return parse_json(self.complete(user, system, image_path))
