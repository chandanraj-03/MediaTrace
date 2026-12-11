"""Deletion and Insertion AUC faithfulness checks for visual attributions."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader

from explainability.gradcam import compute_gradcam_map
from explainability.vit_attention import compute_vit_attention_maps
from models.fusion_model import MediaTraceModel


FRACTIONS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0)


def _target_prob(model: MediaTraceModel, x_sp: torch.Tensor, x_fq: torch.Tensor, target_cls: int) -> float:
    with torch.no_grad():
        logit = float(model(x_sp, x_fq)[0, 0].cpu())
    p_ai = 1.0 / (1.0 + np.exp(-np.clip(logit, -50.0, 50.0)))
    return float(p_ai if target_cls == 1 else (1.0 - p_ai))


def _apply_topk_mask(
    x_sp: torch.Tensor,
    baseline: torch.Tensor,
    order_idx: torch.Tensor,
    frac: float,
    mode: Literal["deletion", "insertion"],
) -> torch.Tensor:
    n_pix = order_idx.numel()
    k = int(round(frac * n_pix))
    mask_flat = torch.zeros(n_pix, device=x_sp.device, dtype=torch.bool)
    if k > 0:
        mask_flat[order_idx[:k]] = True
    mask = mask_flat.view(1, 1, 224, 224)
    if mode == "deletion":
        return torch.where(mask, baseline, x_sp)
    return torch.where(mask, x_sp, baseline)


def evaluate_spatial_faithfulness(
    model: MediaTraceModel,
    loader: DataLoader,
    device: torch.device,
    method: Literal["gradcam", "vit_rollout"] = "gradcam",
    max_images: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Insertion/Deletion AUC for Grad-CAM or ViT Rollout vs. random masking."""
    model.eval()
    model.to(device)
    rng = np.random.default_rng(seed)

    del_curves: list[list[float]] = []
    ins_curves: list[list[float]] = []
    rand_del_curves: list[list[float]] = []
    rand_ins_curves: list[list[float]] = []

    processed = 0
    for batch in loader:
        for i in range(batch["x_spatial"].shape[0]):
            if processed >= max_images:
                break
            x_sp = batch["x_spatial"][i : i + 1].to(device)
            x_fq = batch["x_freq"][i : i + 1].to(device)

            with torch.no_grad():
                init_logit = float(model(x_sp, x_fq)[0, 0].cpu())
            target_cls = 1 if init_logit >= 0.0 else 0

            if method == "gradcam":
                sal_map, _ = compute_gradcam_map(model, x_sp, x_fq, target_class=target_cls)
            elif method == "vit_rollout":
                sal_map = compute_vit_attention_maps(model, x_sp)["rollout_map"]  # type: ignore[assignment]
            else:
                raise ValueError(f"Unsupported spatial attribution method: {method}")

            order_idx = torch.from_numpy(np.argsort(-sal_map.reshape(-1))).to(device)
            rand_perm = torch.from_numpy(rng.permutation(224 * 224)).to(device)
            baseline = TF.gaussian_blur(x_sp, kernel_size=[21, 21], sigma=[7.0, 7.0])

            d_curve, i_curve, rd_curve, ri_curve = [], [], [], []
            for frac in FRACTIONS:
                x_del = _apply_topk_mask(x_sp, baseline, order_idx, frac, "deletion")
                x_ins = _apply_topk_mask(x_sp, baseline, order_idx, frac, "insertion")
                xr_del = _apply_topk_mask(x_sp, baseline, rand_perm, frac, "deletion")
                xr_ins = _apply_topk_mask(x_sp, baseline, rand_perm, frac, "insertion")

                d_curve.append(_target_prob(model, x_del, x_fq, target_cls))
                i_curve.append(_target_prob(model, x_ins, x_fq, target_cls))
                rd_curve.append(_target_prob(model, xr_del, x_fq, target_cls))
                ri_curve.append(_target_prob(model, xr_ins, x_fq, target_cls))

            del_curves.append(d_curve)
            ins_curves.append(i_curve)
            rand_del_curves.append(rd_curve)
            rand_ins_curves.append(ri_curve)
            processed += 1
        if processed >= max_images:
            break

    fr = np.asarray(FRACTIONS, dtype=np.float64)
    mean_del = np.mean(del_curves, axis=0)
    mean_ins = np.mean(ins_curves, axis=0)
    mean_rdel = np.mean(rand_del_curves, axis=0)
    mean_rins = np.mean(rand_ins_curves, axis=0)

    del_auc = float(np.trapezoid(mean_del, fr))
    ins_auc = float(np.trapezoid(mean_ins, fr))
    rdel_auc = float(np.trapezoid(mean_rdel, fr))
    rins_auc = float(np.trapezoid(mean_rins, fr))

    return {
        "method": method,
        "n_images": processed,
        "fractions": list(FRACTIONS),
        "deletion_curve": [round(float(x), 4) for x in mean_del],
        "insertion_curve": [round(float(x), 4) for x in mean_ins],
        "deletion_auc": round(del_auc, 4),
        "insertion_auc": round(ins_auc, 4),
        "random_deletion_auc": round(rdel_auc, 4),
        "random_insertion_auc": round(rins_auc, 4),
        "deletion_gain_over_random": round(rdel_auc - del_auc, 4),
        "insertion_gain_over_random": round(ins_auc - rins_auc, 4),
    }
