"""Grad-CAM visual explanation generator for Branch A (ResNet50)."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from models.fusion_model import MediaTraceModel


def compute_gradcam_map(
    model: MediaTraceModel,
    x_spatial: torch.Tensor,
    x_freq: torch.Tensor,
    target_class: int | None = None,
) -> tuple[np.ndarray, float]:
    """Compute `[224, 224]` normalized Grad-CAM saliency map and scalar logit.

    Supports both standalone CNN (`exp1`) and fused models (`exp4/exp5/exp7`).
    """
    if "cnn" not in model.branches:
        raise ValueError("Grad-CAM requires 'cnn' branch to be active in the model.")

    model.eval()
    cnn_branch = model.branches["cnn"]
    target_layer = cnn_branch.target_gradcam_layer()

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_mod: torch.nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        activations.append(out)

    def bwd_hook(_mod: torch.nn.Module, _grad_in: tuple[torch.Tensor, ...], grad_out: tuple[torch.Tensor, ...]) -> None:
        gradients.append(grad_out[0])

    h_f = target_layer.register_forward_hook(fwd_hook)
    h_b = target_layer.register_full_backward_hook(bwd_hook)

    try:
        x_sp = x_spatial.detach().clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logit = model(x_sp, x_freq.detach())[0, 0]
            # If target_class==0 (REAL), differentiate negative logit so map highlights REAL evidence
            prob_ai = float(torch.sigmoid(logit).detach().cpu())
            cls_idx = (1 if prob_ai >= 0.5 else 0) if target_class is None else target_class
            score = logit if cls_idx == 1 else -logit
            score.backward()

        act = activations[0].detach()[0]      # [C, H, W]
        grad = gradients[0].detach()[0]       # [C, H, W]
        weights = grad.mean(dim=(-2, -1), keepdim=True)
        cam = F.relu((weights * act).sum(dim=0, keepdim=True).unsqueeze(0))
        cam_up = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
        cam_np = cam_up.cpu().numpy().astype(np.float32)
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np, float(logit.detach().cpu())
    finally:
        h_f.remove()
        h_b.remove()
        model.zero_grad(set_to_none=True)


def render_heatmap_overlay(
    rgb_uint8_224: np.ndarray,
    saliency_224: np.ndarray,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Blend normalized `[224, 224]` saliency map onto `[224, 224, 3]` RGB uint8 image."""
    heat_uint8 = np.clip(saliency_224 * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_uint8, colormap)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    overlay = (1.0 - alpha) * rgb_uint8_224.astype(np.float32) + alpha * heat_rgb.astype(np.float32)
    return np.clip(overlay, 0, 255).astype(np.uint8)
