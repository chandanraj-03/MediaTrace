"""ViT-Tiny Attention Rollout and final-block CLS attention visualization."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from models.fusion_model import MediaTraceModel


VIT_ATTENTION_CAVEAT = (
    "Attention Rollout summarizes multi-head self-attention weights across Transformer blocks; "
    "high-attention regions reflect patch weighting inside ViT-Tiny and do not constitute causal proof of manipulation."
)


@torch.no_grad()
def compute_vit_attention_maps(
    model: MediaTraceModel,
    x_spatial: torch.Tensor,
    discard_ratio: float = 0.0,
) -> dict[str, object]:
    """Compute Attention Rollout `[224, 224]` and final-block CLS attention `[224, 224]`."""
    if "vit" not in model.branches:
        raise ValueError("ViT attention visualization requires 'vit' branch to be active.")

    model.eval()
    vit_branch = model.branches["vit"]

    with vit_branch.capture_attention_maps() as attn_blocks:
        _ = vit_branch(x_spatial)

    if not attn_blocks:
        raise RuntimeError("No attention maps captured from ViTBranch.")

    num_tokens = attn_blocks[0].shape[-1]
    eye = torch.eye(num_tokens, device=attn_blocks[0].device, dtype=torch.float32)
    rollout = eye.clone()

    last_cls_map: np.ndarray | None = None
    for idx, blk_attn in enumerate(attn_blocks):
        # blk_attn: [1, num_heads, N, N]
        a = blk_attn[0].float().mean(dim=0)  # [N, N]
        if discard_ratio > 0.0:
            flat = a.view(-1)
            k = int(flat.numel() * discard_ratio)
            if k > 0:
                thresh = torch.kthvalue(flat, k).values
                a = torch.where(a < thresh, torch.zeros_like(a), a)
        a = 0.5 * a + 0.5 * eye
        a = a / a.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        rollout = a @ rollout

        if idx == len(attn_blocks) - 1:
            last_cls_map = _tokens_to_224_map(blk_attn[0].float().mean(dim=0)[0, 1:])

    rollout_map = _tokens_to_224_map(rollout[0, 1:])
    return {
        "rollout_map": rollout_map,
        "last_block_cls_map": last_cls_map if last_cls_map is not None else rollout_map,
        "caveat": VIT_ATTENTION_CAVEAT,
    }


def _tokens_to_224_map(patch_scores: torch.Tensor) -> np.ndarray:
    """Reshape 196 patch scores to `14x14`, upsample to `224x224`, and normalize `[0, 1]`."""
    side = int(round(patch_scores.numel() ** 0.5))
    grid = patch_scores.view(1, 1, side, side)
    up = F.interpolate(grid, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
    arr = up.cpu().numpy().astype(np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo > 1e-8:
        arr = (arr - lo) / (hi - lo)
    else:
        arr = np.zeros_like(arr)
    return arr
