"""Image generation for the two benchmarked models (paper: SDXL + SDXL-Turbo)."""
from __future__ import annotations

import time
from pathlib import Path

MODELS = {
    "sdxl": {"hf_id": "stabilityai/stable-diffusion-xl-base-1.0", "steps": 30, "guidance": 7.0,
             "steps_range": (20, 50), "guidance_range": (3.0, 9.0), "negative_prompt": True},
    # Turbo is distilled for 1-4 steps without classifier-free guidance; a negative prompt does nothing at CFG 0
    "sdxl-turbo": {"hf_id": "stabilityai/sdxl-turbo", "steps": 4, "guidance": 0.0,
                   "steps_range": (1, 4), "guidance_range": (0.0, 0.0), "negative_prompt": False},
}


def clamp_params(model: str, steps, guidance, negative_prompt: str = "") -> dict:
    """Tool-side guardrail: keep the agent's requested sampler settings inside the model's valid range.

    `None` means the model default. Returns the applied values and whether anything was changed.
    """
    cfg = MODELS[model]

    def clip(v, lo, hi, cast):
        if v is None:
            return None
        try:
            return cast(min(max(cast(v), lo), hi))
        except (TypeError, ValueError):
            return None

    out = {"steps": clip(steps, *cfg["steps_range"], int),
           "guidance": clip(guidance, *cfg["guidance_range"], float),
           "negative_prompt": negative_prompt if cfg["negative_prompt"] else ""}
    out["clamped"] = (out["steps"] != steps or out["guidance"] != guidance
                      or out["negative_prompt"] != negative_prompt)
    return out


def load_model_pipeline(hf_id: str, device: str | None = None):
    import torch
    from diffusers import AutoPipelineForText2Image

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda":  # fp16 weights: half the download and the GPU memory
        pipe = AutoPipelineForText2Image.from_pretrained(hf_id, torch_dtype=torch.float16, variant="fp16",
                                                         use_safetensors=True)
    else:
        pipe = AutoPipelineForText2Image.from_pretrained(hf_id, torch_dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device), device


def generate_images(bank: list[dict], model_key: str, output_dir: str | Path) -> list[dict]:
    """One image per prompt using the prompt's fixed seed, so both models see identical seeds."""
    import torch

    cfg = MODELS[model_key]
    out = Path(output_dir) / model_key
    out.mkdir(parents=True, exist_ok=True)
    pipe = device = None  # loaded lazily so a fully cached run needs no GPU
    rows = []
    for item in bank:
        path = out / f"{item['prompt_id']:04d}.png"
        latency = None
        if not path.exists():  # resume: keep images from an interrupted run
            if pipe is None:
                pipe, device = load_model_pipeline(cfg["hf_id"])
            gen = torch.Generator(device=device).manual_seed(item["seed"])
            t0 = time.time()
            img = pipe(prompt=item["prompt"], generator=gen, num_inference_steps=cfg["steps"],
                       guidance_scale=cfg["guidance"]).images[0]
            latency = round(time.time() - t0, 3)
            img.save(path)
        rows.append({**item, "model": model_key, "image_path": str(path),
                     "steps": cfg["steps"], "guidance": cfg["guidance"], "latency_s": latency})
    return rows


class DiffusersGenerator:
    """The agent's `generate_image(prompt, negative_prompt, model, seed, steps, CFG)` tool.

    Pipelines are loaded once per model and reused across rounds and prompts.
    """

    def __init__(self, device: str | None = None):
        self.device = device
        self._pipes: dict = {}

    def generate(self, prompt: str, out_path: str | Path, model: str = "sdxl", seed: int = 0,
                 negative_prompt: str | None = None, steps: int | None = None,
                 guidance: float | None = None) -> float:
        import torch

        cfg = MODELS[model]
        if model not in self._pipes:
            self._pipes[model] = load_model_pipeline(cfg["hf_id"], self.device)
        pipe, device = self._pipes[model]
        gen = torch.Generator(device=device).manual_seed(int(seed))
        t0 = time.time()
        img = pipe(prompt=prompt, negative_prompt=negative_prompt or None, generator=gen,
                   num_inference_steps=int(steps or cfg["steps"]),
                   guidance_scale=float(cfg["guidance"] if guidance is None else guidance)).images[0]
        latency = round(time.time() - t0, 3)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path)
        return latency


class MockGenerator:
    """Offline stand-in: writes the prompt onto a plain canvas. For smoke tests and UI work only."""

    def generate(self, prompt: str, out_path: str | Path, model: str = "sdxl", seed: int = 0,
                 negative_prompt: str | None = None, steps: int | None = None,
                 guidance: float | None = None) -> float:
        import textwrap

        from PIL import Image, ImageDraw

        rng = (int(seed) * 2654435761) & 0xFFFFFF
        img = Image.new("RGB", (512, 512), ((rng >> 16) % 128 + 100, (rng >> 8) % 128 + 100, rng % 128 + 100))
        ImageDraw.Draw(img).multiline_text((16, 16), "\n".join(textwrap.wrap(prompt, 48)[:20]), fill=(20, 20, 20))
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path)
        return 0.0
