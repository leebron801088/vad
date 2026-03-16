"""CLIP visual/text wrapper implementations."""

from __future__ import annotations

import hashlib
from typing import Iterable

import torch
from torch import nn

try:
    import open_clip
except ImportError:  # pragma: no cover - optional dependency for real training.
    open_clip = None


def _freeze_module(module: nn.Module, freeze: bool) -> None:
    if freeze:
        module.requires_grad_(False)


class DummyVisualEncoder(nn.Module):
    """Small image encoder used for offline dry-runs and tests."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.projection = nn.Linear(128, embed_dim)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """Encode frames shaped `[batch, time, channels, height, width]`."""

        batch_size, num_frames = frames.shape[:2]
        flattened = frames.reshape(batch_size * num_frames, *frames.shape[2:])
        features = self.network(flattened).flatten(1)
        embeddings = self.projection(features)
        return embeddings.reshape(batch_size, num_frames, -1)


class DummyTextEncoder(nn.Module):
    """Deterministic text encoder for smoke tests and dry-runs."""

    def __init__(self, embed_dim: int, vocab_size: int = 256, max_length: int = 64) -> None:
        super().__init__()
        self.max_length = max_length
        self.token_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.projection = nn.Linear(embed_dim, embed_dim)
        with torch.random.fork_rng():
            torch.manual_seed(7)
            nn.init.normal_(self.token_embedding.weight, std=0.02)
            nn.init.xavier_uniform_(self.projection.weight)
            nn.init.zeros_(self.projection.bias)

    def tokenize(self, prompts: Iterable[str], device: torch.device) -> torch.Tensor:
        """Convert text prompts into fixed-length integer tokens."""

        token_rows: list[list[int]] = []
        for prompt in prompts:
            digest = hashlib.sha256(prompt.encode("utf-8")).digest()
            ids = [value for value in digest[: self.max_length]]
            ids.extend([0] * max(self.max_length - len(ids), 0))
            token_rows.append(ids[: self.max_length])
        return torch.tensor(token_rows, dtype=torch.long, device=device)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Encode token ids into prompt embeddings."""

        embedded = self.token_embedding(token_ids)
        mask = (token_ids != 0).unsqueeze(-1)
        denom = mask.sum(dim=1).clamp(min=1)
        pooled = (embedded * mask).sum(dim=1) / denom
        return self.projection(pooled)


class CLIPVisualEncoderWrapper(nn.Module):
    """Wrapper around either OpenCLIP image encoding or a local dummy encoder."""

    def __init__(self, backend: str, model: nn.Module, embed_dim: int) -> None:
        super().__init__()
        self.backend = backend
        self.model = model
        self.embed_dim = embed_dim

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """Encode frames into framewise embeddings."""

        if self.backend == "dummy":
            return self.model(frames)

        batch_size, num_frames = frames.shape[:2]
        flattened = frames.reshape(batch_size * num_frames, *frames.shape[2:])
        embeddings = self.model.encode_image(flattened)
        return embeddings.reshape(batch_size, num_frames, -1)


class CLIPTextEncoderWrapper(nn.Module):
    """Wrapper around either OpenCLIP text encoding or a local dummy encoder."""

    def __init__(
        self,
        backend: str,
        model: nn.Module,
        embed_dim: int,
        tokenizer=None,
    ) -> None:
        super().__init__()
        self.backend = backend
        self.model = model
        self.embed_dim = embed_dim
        self.tokenizer = tokenizer

    def encode_prompts(self, prompts: list[str], device: torch.device) -> torch.Tensor:
        """Encode prompt strings into text embeddings."""

        if not prompts:
            return torch.zeros(0, self.embed_dim, device=device)

        if self.backend == "dummy":
            token_ids = self.model.tokenize(prompts, device=device)
            return self.model(token_ids)

        tokenized = self.tokenizer(prompts).to(device)
        return self.model.encode_text(tokenized)


def build_clip_wrappers(config: dict) -> tuple[CLIPVisualEncoderWrapper, CLIPTextEncoderWrapper, int]:
    """Build visual and text wrappers from config."""

    clip_cfg = config["model"]["clip"]
    backend = clip_cfg.get("backend", "dummy")
    embed_dim = int(clip_cfg.get("embed_dim", config["dataset"]["feature_dim"]))

    if backend == "dummy":
        visual_model = DummyVisualEncoder(embed_dim=embed_dim)
        text_model = DummyTextEncoder(embed_dim=embed_dim)
        _freeze_module(visual_model, bool(clip_cfg.get("freeze_visual", True)))
        _freeze_module(text_model, bool(clip_cfg.get("freeze_text", True)))
        return (
            CLIPVisualEncoderWrapper(backend=backend, model=visual_model, embed_dim=embed_dim),
            CLIPTextEncoderWrapper(backend=backend, model=text_model, embed_dim=embed_dim),
            embed_dim,
        )

    if open_clip is None:
        raise ImportError(
            "open_clip_torch is required for backend='open_clip'. "
            "Install dependencies from requirements.txt or switch backend to 'dummy' for dry-runs."
        )

    model_name = clip_cfg.get("model_name", "ViT-B-32")
    pretrained = clip_cfg.get("pretrained")
    clip_model, _, _ = open_clip.create_model_and_transforms(model_name=model_name, pretrained=pretrained)
    tokenizer = open_clip.get_tokenizer(model_name)
    _freeze_module(clip_model.visual, bool(clip_cfg.get("freeze_visual", True)))
    _freeze_module(clip_model.transformer, bool(clip_cfg.get("freeze_text", True)))

    projection = getattr(clip_model, "text_projection", None)
    if projection is not None:
        embed_dim = int(projection.shape[-1])

    return (
        CLIPVisualEncoderWrapper(backend=backend, model=clip_model, embed_dim=embed_dim),
        CLIPTextEncoderWrapper(backend=backend, model=clip_model, embed_dim=embed_dim, tokenizer=tokenizer),
        embed_dim,
    )
