"""Unit and integration tests for temporal video model, dataset, and pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi.testclient import TestClient

from api.main import create_app
from explainability.pipeline import ExplainabilityPipeline
from models.fusion_model import MediaTraceModel
from models.video_model import MediaTraceVideoModel
from preprocessing.video_dataset import VideoClipDataset, discover_video_samples


def _write_dummy_avi(path: Path, num_frames: int = 6, size: tuple[int, int] = (256, 256), seed: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12.0, size)
    assert writer.isOpened()
    rng = np.random.default_rng(seed)
    try:
        for _ in range(num_frames):
            writer.write(rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8))
    finally:
        writer.release()


def test_video_model_forward_and_stage_config(tmp_path: Path) -> None:
    img_model = MediaTraceModel(active_branches=("cnn", "vit", "frequency"), pretrained=False)
    img_ckpt = tmp_path / "img.pt"
    torch.save({"model_state_dict": img_model.state_dict()}, img_ckpt)

    vid_model = MediaTraceVideoModel(active_branches=("cnn", "vit", "frequency"), pretrained=False)
    vid_model.load_image_checkpoint(img_ckpt)

    vid_model.configure_stage("head_only")
    assert all(not p.requires_grad for p in vid_model.backbone.parameters())
    assert all(p.requires_grad for p in vid_model.temporal_head.parameters())

    vid_model.configure_stage("stage2_unfreeze")
    assert any(p.requires_grad for p in vid_model.backbone.parameters())

    x_sp = torch.randn(2, 4, 3, 224, 224)
    x_fq = torch.rand(2, 4, 3, 224, 224)
    out = vid_model.forward_with_details(x_sp, x_fq)
    assert out["logits"].shape == (2, 1)
    assert out["frame_logits"].shape == (2, 4)
    assert out["temporal_weights"].shape == (2, 4)
    assert torch.allclose(out["temporal_weights"].sum(dim=-1), torch.ones(2), atol=1e-5)


def test_video_dataset_discovery_and_temporal_api(tmp_path: Path) -> None:
    for i in range(3):
        _write_dummy_avi(tmp_path / "data" / "real" / f"r{i}.avi", seed=10 + i)
        _write_dummy_avi(tmp_path / "data" / "fake" / f"f{i}.avi", seed=20 + i)

    samples = discover_video_samples(tmp_path / "data", val_ratio=0.34, seed=42)
    assert len(samples) == 6
    train_samples = [s for s in samples if s.split == "train"]
    val_samples = [s for s in samples if s.split == "val"]
    assert len(train_samples) >= 2 and len(val_samples) >= 2

    ds = VideoClipDataset(train_samples, num_frames=4, is_train=True)
    item = ds[0]
    assert item["x_spatial"].shape == (4, 3, 224, 224)
    assert item["x_freq"].shape == (4, 3, 224, 224)

    img_model = MediaTraceModel(active_branches=("cnn", "vit", "frequency"), pretrained=False)
    img_ckpt = tmp_path / "img.pt"
    torch.save({"model_state_dict": img_model.state_dict()}, img_ckpt)

    vid_model = MediaTraceVideoModel(active_branches=("cnn", "vit", "frequency"), pretrained=False)
    vid_ckpt = tmp_path / "vid.pt"
    torch.save(
        {
            "model_state_dict": vid_model.state_dict(),
            "val_threshold": 0.4,
            "temperature": 1.2,
        },
        vid_ckpt,
    )

    pipe = ExplainabilityPipeline(
        ckpt_path=img_ckpt,
        video_ckpt_path=vid_ckpt,
        device=torch.device("cpu"),
    )
    client = TestClient(create_app(pipeline_override=pipe))

    health = client.get("/health").json()
    assert health["temporal_model_loaded"] is True

    avi_bytes = (tmp_path / "data" / "fake" / "f0.avi").read_bytes()
    resp_temp = client.post(
        "/api/v1/analyze?num_frames=4&aggregation=temporal",
        files={"file": ("f0.avi", avi_bytes, "video/x-msvideo")},
    )
    assert resp_temp.status_code == 200
    assert resp_temp.json()["aggregation_method"] == "temporal"
    assert len(resp_temp.json()["frame_results"]) == 4

    resp_mc = client.post(
        "/api/v1/analyze?num_frames=4&aggregation=mean_logit&crop_mode=multi_crop",
        files={"file": ("f0.avi", avi_bytes, "video/x-msvideo")},
    )
    assert resp_mc.status_code == 200
    assert resp_mc.json()["aggregation_method"] == "mean_logit+multi_crop"
