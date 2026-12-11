"""API validation, security, and report generation tests."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image

from api.main import MAX_UPLOAD_BYTES, MAX_VIDEO_UPLOAD_BYTES, create_app
from explainability.pipeline import ExplainabilityPipeline
from models.fusion_model import MediaTraceModel


def _make_png_bytes(size: tuple[int, int] = (256, 256), fmt: str = "PNG") -> bytes:
    arr = np.random.default_rng(3).integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format=fmt)
    return buf.getvalue()


def _make_avi_bytes(tmp_dir: Path, num_frames: int = 12, size: tuple[int, int] = (256, 256)) -> bytes:
    vid_path = tmp_dir / "sample.avi"
    writer = cv2.VideoWriter(
        str(vid_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        12.0,
        size,
    )
    assert writer.isOpened(), "OpenCV VideoWriter failed to open MJPG AVI"
    rng = np.random.default_rng(7)
    try:
        for _ in range(num_frames):
            frame = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return vid_path.read_bytes()


def test_api_analyze_report_and_security_guards(tmp_path: Path) -> None:
    model = MediaTraceModel(active_branches=("cnn", "vit", "frequency"), pretrained=False)
    ckpt = tmp_path / "opt_c.pt"
    torch.save({"model_state_dict": model.state_dict()}, ckpt)
    pipe = ExplainabilityPipeline(ckpt_path=ckpt, device=torch.device("cpu"))
    client = TestClient(create_app(pipeline_override=pipe))

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["model_loaded"] is True

    # Valid PNG upload
    png_bytes = _make_png_bytes()
    resp = client.post("/api/v1/analyze", files={"file": ("sample.png", png_bytes, "image/png")})
    assert resp.status_code == 200
    data = resp.json()
    assert data["prediction"] in {"REAL", "AI-GENERATED"}
    assert data["metadata"]["format"] == "PNG"
    assert {"original_224", "cnn_gradcam", "vit_attention", "fft_spectrum", "raps_profile"} <= set(data["visuals_png_b64"].keys())

    # Report export (HTML & JSON)
    rep_html = client.post("/api/v1/report?report_format=html", files={"file": ("sample.png", png_bytes, "image/png")})
    assert rep_html.status_code == 200
    assert "MediaTrace" in rep_html.text

    rep_json = client.post("/api/v1/report?report_format=json", files={"file": ("sample.png", png_bytes, "image/png")})
    assert rep_json.status_code == 200
    assert rep_json.json()["prediction"] in {"REAL", "AI-GENERATED"}

    # Invalid file bytes rejected
    bad = client.post("/api/v1/analyze", files={"file": ("evil.jpg", b"not-an-image", "image/jpeg")})
    assert bad.status_code == 400

    # Unsupported GIF format rejected
    gif_bytes = _make_png_bytes(fmt="GIF")
    bad_fmt = client.post("/api/v1/analyze", files={"file": ("anim.gif", gif_bytes, "image/gif")})
    assert bad_fmt.status_code == 400

    # Oversized payload rejected (> 10 MB)
    big_bytes = b"0" * (MAX_UPLOAD_BYTES + 1)
    too_big = client.post("/api/v1/analyze", files={"file": ("huge.jpg", big_bytes, "image/jpeg")})
    assert too_big.status_code == 413


def test_api_video_group_of_frames_and_reports(tmp_path: Path) -> None:
    model = MediaTraceModel(active_branches=("cnn", "vit", "frequency"), pretrained=False)
    ckpt = tmp_path / "opt_c.pt"
    torch.save({"model_state_dict": model.state_dict()}, ckpt)
    pipe = ExplainabilityPipeline(ckpt_path=ckpt, device=torch.device("cpu"))
    client = TestClient(create_app(pipeline_override=pipe))

    video_bytes = _make_avi_bytes(tmp_path, num_frames=10)
    for agg in ("mean_logit", "max_prob", "majority_vote"):
        resp = client.post(
            f"/api/v1/analyze?num_frames=5&aggregation={agg}&crop_mode=center",
            files={"file": ("clip.avi", video_bytes, "video/x-msvideo")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["media_type"] == "video"
        assert data["aggregation_method"] == agg
        assert data["prediction"] in {"REAL", "AI-GENERATED"}
        assert data["metadata"]["media_type"] == "video"
        assert data["metadata"]["sampled_frames"] == 5
        assert len(data["frame_results"]) == 5
        assert sum(1 for f in data["frame_results"] if f["is_representative"]) == 1
        assert {"original_224", "cnn_gradcam", "vit_attention", "fft_spectrum", "raps_profile"} <= set(
            data["visuals_png_b64"].keys()
        )

    # Video HTML & JSON reports
    rep_html = client.post(
        "/api/v1/report?report_format=html&num_frames=4",
        files={"file": ("clip.avi", video_bytes, "video/x-msvideo")},
    )
    assert rep_html.status_code == 200
    assert "Sampled Frame Group Breakdown" in rep_html.text

    rep_json = client.post(
        "/api/v1/report?report_format=json&num_frames=4",
        files={"file": ("clip.avi", video_bytes, "video/x-msvideo")},
    )
    assert rep_json.status_code == 200
    payload = rep_json.json()
    assert payload["media_type"] == "video"
    assert len(payload["frame_results"]) == 4
    assert "thumbnail_b64" not in payload["frame_results"][0]

    # Invalid video bytes rejected
    bad_vid = client.post("/api/v1/analyze", files={"file": ("corrupt.mp4", b"not-a-video", "video/mp4")})
    assert bad_vid.status_code == 400

    # Oversized video rejected (> 50 MB)
    huge_vid = b"0" * (MAX_VIDEO_UPLOAD_BYTES + 1)
    too_big_vid = client.post("/api/v1/analyze", files={"file": ("huge.mp4", huge_vid, "video/mp4")})
    assert too_big_vid.status_code == 413
