"""Branch B: Lightweight pretrained ViT-Tiny global feature extractor with attention capture."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Literal

import timm
import torch
import torch.nn as nn


class ViTBranch(nn.Module):
    """ViT-Tiny (`vit_tiny_patch16_224`) extracting 192-d CLS tokens projected to `proj_dim`."""

    def __init__(
        self,
        model_name: str = "vit_tiny_patch16_224",
        pretrained: bool = True,
        proj_dim: int = 256,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            drop_path_rate=drop_path_rate,
        )
        embed_dim = int(self.backbone.num_features)
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, proj_dim),
            nn.LayerNorm(proj_dim),
        )
        self._fully_frozen = False

    def train(self, mode: bool = True) -> ViTBranch:
        super().train(mode)
        if self._fully_frozen:
            self.backbone.eval()
            self.proj.eval()
        return self

    def set_trainable_mode(
        self,
        mode: Literal["full", "frozen", "top_only"],
        unfreeze_last_blocks: int = 2,
    ) -> None:
        """Configure trainable parameters for standalone, Stage 1 frozen, or Stage 2 unfreeze."""
        if mode == "frozen":
            self._fully_frozen = True
            for p in self.parameters():
                p.requires_grad = False
            self.eval()
            return

        self._fully_frozen = False
        for p in self.proj.parameters():
            p.requires_grad = True

        if mode == "full":
            for p in self.backbone.parameters():
                p.requires_grad = True
        elif mode == "top_only":
            for p in self.backbone.parameters():
                p.requires_grad = False
            if hasattr(self.backbone, "blocks"):
                for blk in self.backbone.blocks[-unfreeze_last_blocks:]:
                    for p in blk.parameters():
                        p.requires_grad = True
            if hasattr(self.backbone, "norm"):
                for p in self.backbone.norm.parameters():
                    p.requires_grad = True
        else:
            raise ValueError(f"Unsupported ViT trainable mode: {mode}")

    @contextmanager
    def capture_attention_maps(self) -> Iterator[list[torch.Tensor]]:
        """Temporarily disable fused SDPA and collect `[B, H, N, N]` attention tensors."""
        captured: list[torch.Tensor] = []
        handles = []
        orig_fused: list[tuple[nn.Module, bool]] = []

        for blk in self.backbone.blocks:
            attn = blk.attn
            if hasattr(attn, "fused_attn"):
                orig_fused.append((attn, bool(attn.fused_attn)))
                attn.fused_attn = False

            def _hook(_mod: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                captured.append(out.detach())

            handles.append(attn.attn_drop.register_forward_hook(_hook))

        try:
            yield captured
        finally:
            for h in handles:
                h.remove()
            for attn, state in orig_fused:
                attn.fused_attn = state

    def forward(self, x_spatial: torch.Tensor) -> torch.Tensor:
        cls_feat = self.backbone(x_spatial)
        return self.proj(cls_feat)
