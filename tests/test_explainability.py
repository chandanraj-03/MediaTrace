"""Unit tests for Grad-CAM, ViT attention rollout, FFT visuals, and faithfulness metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from explainability.faithfulness import evaluate_spatial_faithfulness
from explainability.frequency_visualization import compute_frequency_visuals
from explainability.gradcam import compute_gradcam_map, render_heatmap_overlay
from explainability.pipeline import ExplainabilityPipeline
from explainability.vit_attention import compute_vit_attention_maps
from models.fusion_model import MediaTraceModel


class _MiniExplainDS(Dataset):
    def __len__(self) -> int:
        return 3

    def __getitem__(self, idx: int) -> dict:
        return {
            "x_spatial": torch.randn(3, 224, 224),
            "x_freq": torch.rand(3, 224, 224),
            "label": torch.tensor(float(idx % 2)),
        }


def test_explainability_maps_and_pipeline(tmp_path: Path) -> None:
    model = MediaTraceModel(active_branches=("cnn", "vit", "frequency"), pretrained=False)
    ckpt = tmp_path / "opt_c.pt"
    torch.save({"model_state_dict": model.state_dict()}, ckpt)

    x_sp = torch.randn(1, 3, 224, 224)
    x_fq = torch.rand(1, 3, 224, 224)

    cam_map, _ = compute_gradcam_map(model, x_sp, x_fq)
    assert cam_map.shape == (224, 224)
    assert 0.0 <= float(cam_map.min()) and float(cam_map.max()) <= 1.0

    vit_maps = compute_vit_attention_maps(model, x_sp)
    assert vit_maps["rollout_map"].shape == (224, 224)
    assert "causal proof" in str(vit_maps["caveat"]).lower()

    freq_vis = compute_frequency_visuals(x_fq)
    assert freq_vis["fft_heatmap_rgb"].shape == (224, 224, 3)
    assert len(freq_vis["raps_plot_png"]) > 100

    overlay = render_heatmap_overlay(np.zeros((224, 224, 3), dtype=np.uint8), cam_map)
    assert overlay.shape == (224, 224, 3)

    pipe = ExplainabilityPipeline(ckpt_path=ckpt, device=torch.device("cpu"))
    rgb = Image.fromarray(np.random.default_rng(5).integers(0, 255, size=(256, 256, 3), dtype=np.uint8))
    res = pipe.analyze_image(rgb)
    assert res["prediction"] in {"REAL", "AI-GENERATED"}
    assert {"original_224", "cnn_gradcam", "vit_attention", "fft_spectrum", "raps_profile"} <= set(res["visuals_png_b64"].keys())

    loader = DataLoader(_MiniExplainDS(), batch_size=2)
    faith = evaluate_spatial_faithfulness(model, loader, torch.device("cpu"), method="gradcam", max_images=2)
    assert faith["n_images"] == 2
    assert 0.0 <= faith["deletion_auc"] <= 1.0
