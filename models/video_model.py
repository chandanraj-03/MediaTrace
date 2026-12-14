"""Temporal video extension wrapping MediaTraceModel with attention pooling and frame-diff cues."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.fusion_model import MediaTraceModel


class TemporalAttentionPool(nn.Module):
    """Gated attention pooling over `[B, T, D]` per-frame embeddings."""

    def __init__(self, embed_dim: int, attn_dim: int = 128) -> None:
        super().__init__()
        self.proj_v = nn.Linear(embed_dim, attn_dim)
        self.proj_u = nn.Linear(embed_dim, attn_dim)
        self.score = nn.Linear(attn_dim, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T, D]
        gated = torch.tanh(self.proj_v(x)) * torch.sigmoid(self.proj_u(x))
        scores = self.score(gated).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(~mask, -torch.inf)
        weights = F.softmax(scores.float(), dim=1).to(x.dtype)
        pooled = torch.sum(x * weights.unsqueeze(-1), dim=1)  # [B, D]
        return pooled, weights


class MediaTraceVideoModel(nn.Module):
    """Group-of-frames temporal forensics model built atop frame branches."""

    def __init__(
        self,
        active_branches: Sequence[str] = ("cnn", "vit", "frequency"),
        pretrained: bool = False,
        proj_dim: int = 256,
        hidden_dim: int = 256,
        dropout: float = 0.3,
        freeze_cnn_bn: bool = True,
        vit_drop_path: float = 0.1,
        l2_normalize: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = MediaTraceModel(
            active_branches=active_branches,
            pretrained=pretrained,
            proj_dim=proj_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            freeze_cnn_bn=freeze_cnn_bn,
            vit_drop_path=vit_drop_path,
            l2_normalize=l2_normalize,
        )
        feat_dim = proj_dim * len(self.backbone.active_branches)
        self.temporal_pool = TemporalAttentionPool(embed_dim=feat_dim, attn_dim=128)
        self.temporal_head = nn.Sequential(
            nn.LayerNorm(feat_dim * 2),
            nn.Dropout(p=dropout),
            nn.Linear(feat_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 1),
        )

    def load_image_checkpoint(self, ckpt_path: Path) -> None:
        """Initialize spatial/frequency branches and frame head from a trained image checkpoint."""
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        state = payload["model_state_dict"] if "model_state_dict" in payload else payload
        self.backbone.load_state_dict(state, strict=True)

    def configure_stage(
        self,
        stage: Literal["head_only", "stage2_unfreeze"],
        unfreeze_vit_blocks: int = 2,
        unfreeze_freq_blocks: int = 1,
    ) -> None:
        """Freeze or partially unfreeze backbone branches alongside trainable temporal layers."""
        for p in self.temporal_pool.parameters():
            p.requires_grad = True
        for p in self.temporal_head.parameters():
            p.requires_grad = True

        if stage == "head_only":
            for p in self.backbone.parameters():
                p.requires_grad = False
        elif stage == "stage2_unfreeze":
            self.backbone.configure_stage(
                "stage2_unfreeze",
                unfreeze_vit_blocks=unfreeze_vit_blocks,
                unfreeze_freq_blocks=unfreeze_freq_blocks,
            )
        else:
            raise ValueError(f"Unknown video training stage: {stage}")

    def forward_with_details(
        self,
        x_spatial: torch.Tensor,
        x_freq: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run group-of-frames inference on `[B, T, 3, 224, 224]` inputs."""
        if x_spatial.ndim != 5 or x_freq.ndim != 5:
            raise ValueError(f"Expected 5D [B, T, C, H, W] tensors, got {x_spatial.shape} and {x_freq.shape}")
        bsz, steps, c, h, w = x_spatial.shape

        if x_freq.shape != x_spatial.shape or not steps:
            raise ValueError("Video streams must match and contain at least one frame.")
        if frame_mask is not None:
            if frame_mask.shape != (bsz, steps) or frame_mask.dtype != torch.bool:
                raise ValueError("frame_mask must be boolean [B, T]")
            if not frame_mask.any(dim=1).all():
                raise ValueError("Each clip needs at least one valid frame.")

        details = self.backbone.forward_with_details(
            x_spatial.reshape(bsz * steps, c, h, w),
            x_freq.reshape(bsz * steps, c, h, w),
        )
        frame_logits = details["logits"].reshape(bsz, steps, 1)  # type: ignore[union-attr]
        frame_feats = details["fused_features"].reshape(bsz, steps, -1)  # type: ignore[union-attr]

        attn_feat, temporal_weights = self.temporal_pool(frame_feats, frame_mask)
        if steps > 1:
            diff = (frame_feats[:, 1:] - frame_feats[:, :-1]).abs()
            if frame_mask is None:
                temp_diff = diff.mean(dim=1)
            else:
                valid_pairs = (frame_mask[:, 1:] & frame_mask[:, :-1]).unsqueeze(-1)
                temp_diff = (diff * valid_pairs).sum(1) / valid_pairs.sum(1).clamp_min(1)
        else:
            temp_diff = torch.zeros_like(attn_feat)

        temporal_residual = self.temporal_head(torch.cat([attn_feat, temp_diff], dim=-1))
        weighted_frame_logit = torch.sum(frame_logits.squeeze(-1) * temporal_weights, dim=1, keepdim=True)
        logits = weighted_frame_logit + temporal_residual

        return {
            "logits": logits,
            "frame_logits": frame_logits.squeeze(-1),
            "temporal_weights": temporal_weights,
        }

    def forward(self, x_spatial: torch.Tensor, x_freq: torch.Tensor, frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_with_details(x_spatial, x_freq, frame_mask)["logits"]
