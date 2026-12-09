"""Automatic metrics (paper Sec. 4, contribution 4).

- CLIPScore (Hessel et al., 2021) with CLIP ViT-B/32.
- Aesthetic score:
    * "laion"     the LAION aesthetic predictor v2 (improved-aesthetic-predictor): an MLP on
                  L2-normalised CLIP ViT-L/14 image embeddings, trained on SAC + LOGOS + AVA ratings.
                  Output is on a ~1-10 scale. This is the one to report.
    * "heuristic" an image-statistics proxy (brightness, contrast, colorfulness) on 0-1. Offline
                  tests only; it is not a model of human aesthetic judgement.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

CLIP_NAME = "openai/clip-vit-base-patch32"
LAION_CLIP_NAME = "openai/clip-vit-large-patch14"
LAION_WEIGHTS_URL = ("https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/"
                     "sac+logos+ava1-l14-linearMSE.pth")
AESTHETIC_SCORERS = ("laion", "heuristic")


def _embeds(out):
    """transformers < 5 returns the projected embedding tensor; >= 5 returns a ModelOutput whose
    pooler_output holds it."""
    import torch

    return out if isinstance(out, torch.Tensor) else out.pooler_output


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def _load_clip():
    from transformers import CLIPModel, CLIPProcessor

    return CLIPModel.from_pretrained(CLIP_NAME).eval().to(_device()), CLIPProcessor.from_pretrained(CLIP_NAME)


def compute_clip_score(prompt: str, image_path: str | Path) -> float:
    """CLIPScore: 2.5 * max(cos(image, text), 0). Text is truncated to CLIP's 77 tokens."""
    import torch

    model, processor = _load_clip()
    image = Image.open(image_path).convert("RGB")
    inputs = processor(text=[prompt], images=image, return_tensors="pt", padding=True, truncation=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        img = _embeds(model.get_image_features(pixel_values=inputs["pixel_values"]))
        txt = _embeds(model.get_text_features(input_ids=inputs["input_ids"],
                                              attention_mask=inputs["attention_mask"]))
    cos = torch.nn.functional.cosine_similarity(img, txt).item()
    return float(2.5 * max(cos, 0.0))


# ------------------------------------------------------------------ LAION aesthetic predictor v2
def _laion_mlp():
    """Same layer layout as the released checkpoint (keys layers.0 ... layers.7)."""
    from torch import nn

    class AestheticMLP(nn.Module):
        def __init__(self, dim: int = 768):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(dim, 1024), nn.Dropout(0.2), nn.Linear(1024, 128), nn.Dropout(0.2),
                nn.Linear(128, 64), nn.Dropout(0.1), nn.Linear(64, 16), nn.Linear(16, 1))

        def forward(self, x):
            return self.layers(x)

    return AestheticMLP()


def _laion_weights_path() -> Path:
    """Local checkpoint: $LAION_AESTHETIC_WEIGHTS, else downloaded once into the torch hub cache."""
    env = os.environ.get("LAION_AESTHETIC_WEIGHTS")
    if env:
        return Path(env)
    import torch

    path = Path(torch.hub.get_dir()) / "laion_aesthetic" / "sac+logos+ava1-l14-linearMSE.pth"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(LAION_WEIGHTS_URL, str(path))
    return path


@lru_cache(maxsize=1)
def _load_laion():
    import torch
    from transformers import CLIPModel, CLIPProcessor

    dev = _device()
    clip = CLIPModel.from_pretrained(LAION_CLIP_NAME).eval().to(dev)
    mlp = _laion_mlp()
    mlp.load_state_dict(torch.load(_laion_weights_path(), map_location="cpu"))
    return clip, CLIPProcessor.from_pretrained(LAION_CLIP_NAME), mlp.eval().to(dev)


def laion_aesthetic_score(image_path: str | Path) -> float:
    import torch

    clip, processor, mlp = _load_laion()
    pixels = processor(images=Image.open(image_path).convert("RGB"), return_tensors="pt")["pixel_values"]
    with torch.no_grad():
        emb = _embeds(clip.get_image_features(pixel_values=pixels.to(clip.device)))
        emb = emb / emb.norm(dim=-1, keepdim=True)
        return float(mlp(emb.float()).item())


def heuristic_aesthetic_score(image_path: str | Path) -> float:
    """Image-statistics proxy on 0-1: mid-range brightness, contrast and colorfulness."""
    arr = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32) / 255.0
    brightness = 1.0 - abs(float(arr.mean()) - 0.5) * 2
    contrast = min(float(arr.std()) / 0.25, 1.0)
    rg, yb = arr[..., 0] - arr[..., 1], 0.5 * (arr[..., 0] + arr[..., 1]) - arr[..., 2]
    colorful = min(float(np.hypot(rg.std(), yb.std())) / 0.3, 1.0)
    return float((brightness + contrast + colorful) / 3)


def compute_aesthetic_score(image_path: str | Path, scorer: str | None = None) -> float:
    """`scorer` defaults to $PROMPTCRAFT_AESTHETIC, else "laion"."""
    scorer = scorer or os.environ.get("PROMPTCRAFT_AESTHETIC", "laion")
    if scorer not in AESTHETIC_SCORERS:
        raise ValueError(f"unknown aesthetic scorer {scorer!r}; choose from {AESTHETIC_SCORERS}")
    return laion_aesthetic_score(image_path) if scorer == "laion" else heuristic_aesthetic_score(image_path)


def compute_metrics_for_records(records: list[dict], aesthetic: str = "laion") -> list[dict]:
    """CLIPScore is computed against the user's original prompt, not the agent's rewrite."""
    return [{**r,
             "clip_score": compute_clip_score(r["prompt"], r["image_path"]),
             "aesthetic_score": compute_aesthetic_score(r["image_path"], aesthetic),
             "aesthetic_model": aesthetic} for r in records]
