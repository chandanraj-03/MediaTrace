"""FastAPI inference and reporting backend decoupled from ML training code."""

from __future__ import annotations

import asyncio
import io
import json
import os
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from PIL import Image, ImageOps, UnidentifiedImageError

from api.report_generator import build_html_report, build_json_report
from api.schemas import AnalysisResponse, HealthResponse, ImageMetadataResponse
from explainability.pipeline import ExplainabilityPipeline
from preprocessing.video_preprocessing import (
    DEFAULT_VIDEO_NUM_FRAMES,
    MAX_VIDEO_NUM_FRAMES,
    extract_video_frames_from_bytes,
    is_video_filename,
)


ROOT = Path(__file__).resolve().parent.parent
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB (images)
MAX_VIDEO_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB (videos)
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
Image.MAX_IMAGE_PIXELS = 40_000_000


def _resolve_default_pipeline_config() -> dict[str, Any]:
    """Load default checkpoint, threshold, and temperature from saved Phase 5/7 artifacts."""
    default_ckpt = ROOT / "checkpoints" / "exp7_option_c_stage2_seed42.pt"
    ckpt = Path(os.environ.get("MEDIATRACE_CKPT", default_ckpt))
    video_ckpt = Path(os.environ.get("MEDIATRACE_VIDEO_CKPT", ROOT / "checkpoints" / "mediatrace_video.pt"))
    metrics_json = ROOT / "experiments" / "runs" / "exp7_option_c_stage2_seed42" / "metrics.json"
    raps_npz = ROOT / "reports" / "real_raps_baseline.npz"

    threshold = 0.5
    temperature = 1.0
    if ckpt.resolve() == default_ckpt.resolve() and metrics_json.is_file():
        data = json.loads(metrics_json.read_text(encoding="utf-8"))
        threshold = float(data.get("val_threshold", 0.5))
        temperature = float(data.get("temperature", 1.0))

    return {
        "ckpt_path": ckpt,
        "video_ckpt_path": video_ckpt if video_ckpt.is_file() else None,
        "threshold": threshold,
        "temperature": temperature,
        "real_raps_npz": raps_npz if raps_npz.is_file() else None,
        "region_profile": Path(os.environ.get("MEDIATRACE_REGION_PROFILE", ROOT / "reports" / "region_evaluation.json")),
        "face_cascade": Path(os.environ["MEDIATRACE_FACE_CASCADE"]) if os.environ.get("MEDIATRACE_FACE_CASCADE") else None,
        "human_ckpt_path": Path(os.environ.get("MEDIATRACE_HUMAN_CKPT", ROOT / "checkpoints" / "mediatrace_human_expert.pt")),
        "human_profile": Path(os.environ.get("MEDIATRACE_HUMAN_PROFILE", ROOT / "reports" / "human_expert_profile.json")),
    }


def _validate_and_decode_upload(raw_bytes: bytes, filename: str) -> tuple[Image.Image, ImageMetadataResponse]:
    """Enforce upload size, allowed magic/image format, pixel ceiling, and strip EXIF."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty upload.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            fmt = (probe.format or "").upper()
            probe.verify()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or unsupported image file: {exc}") from exc

    if fmt not in ALLOWED_FORMATS:
        raise HTTPException(status_code=400, detail=f"Unsupported format '{fmt}'. Allowed: {sorted(ALLOWED_FORMATS)}")

    with Image.open(io.BytesIO(raw_bytes)) as img:
        has_exif = bool(img.info.get("exif"))
        oriented = ImageOps.exif_transpose(img)
        w, h = oriented.size
        rgb = oriented.convert("RGB")
        clean_rgb = Image.frombytes("RGB", rgb.size, rgb.tobytes())

    safe_name = Path(filename or "upload.jpg").name
    meta = ImageMetadataResponse(
        filename=safe_name,
        width=w,
        height=h,
        format=fmt,
        file_size_bytes=len(raw_bytes),
        has_exif=has_exif,
    )
    return clean_rgb, meta


def _is_video_upload(filename: str | None, content_type: str | None) -> bool:
    return is_video_filename(filename) or (content_type or "").lower().startswith("video/")


def _validate_and_decode_video(
    raw_bytes: bytes,
    filename: str,
    num_frames: int,
) -> tuple[list[Any], ImageMetadataResponse]:
    """Enforce video size ceiling and extract uniformly sampled RGB frames."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty upload.")
    if len(raw_bytes) > MAX_VIDEO_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Video exceeds {MAX_VIDEO_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )
    try:
        frames, meta_dict = extract_video_frames_from_bytes(
            raw_bytes=raw_bytes,
            filename=filename,
            num_frames=num_frames,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or unsupported video file: {exc}") from exc
    return frames, ImageMetadataResponse(**meta_dict)


def create_app(pipeline_override: ExplainabilityPipeline | None = None) -> FastAPI:
    app = FastAPI(title="MediaTrace API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    state: dict[str, Any] = {
        "pipeline": pipeline_override,
        "lock": asyncio.Lock(),
        "ckpt_name": "override" if pipeline_override is not None else "",
    }

    def _get_pipeline() -> ExplainabilityPipeline:
        if state["pipeline"] is not None:
            return state["pipeline"]
        cfg = _resolve_default_pipeline_config()
        ckpt = Path(cfg["ckpt_path"])
        if not ckpt.is_file():
            raise HTTPException(status_code=503, detail=f"Model checkpoint not found: {ckpt.name}")
        state["ckpt_name"] = ckpt.name
        state["pipeline"] = ExplainabilityPipeline(
            ckpt_path=ckpt,
            threshold=cfg["threshold"],
            temperature=cfg["temperature"],
            real_raps_npz=cfg["real_raps_npz"],
            video_ckpt_path=cfg["video_ckpt_path"],
            region_profile=cfg["region_profile"],
            face_cascade=cfg["face_cascade"],
            human_ckpt_path=cfg["human_ckpt_path"],
            human_profile=cfg["human_profile"],
        )
        return state["pipeline"]

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        pipe = state["pipeline"]
        loaded = pipe is not None
        if not loaded:
            cfg = _resolve_default_pipeline_config()
            loaded = Path(cfg["ckpt_path"]).is_file()
            temporal_loaded = cfg["video_ckpt_path"] is not None
            human_loaded = cfg["human_ckpt_path"].is_file() and cfg["human_profile"].is_file()
            ckpt_name = Path(cfg["ckpt_path"]).name
            device_str = "cuda" if torch.cuda.is_available() else "cpu"
            branches = ["cnn", "vit", "frequency"]
        else:
            ckpt_name = state["ckpt_name"] or "loaded"
            temporal_loaded = pipe.video_model is not None
            human_loaded = pipe.human_model is not None
            device_str = str(pipe.device)
            branches = list(pipe.active_branches)
        return HealthResponse(
            status="ok",
            model_loaded=loaded,
            temporal_model_loaded=temporal_loaded,
            human_model_loaded=human_loaded,
            checkpoint=ckpt_name,
            device=device_str,
            active_branches=branches,
        )

    async def _run_media_analysis(
        file: UploadFile,
        num_frames: int,
        aggregation: str,
        crop_mode: str,
    ) -> tuple[ImageMetadataResponse, dict[str, Any]]:
        raw = await file.read()
        filename = file.filename or "upload"
        pipe = _get_pipeline()
        if _is_video_upload(filename, file.content_type):
            frames, meta = _validate_and_decode_video(raw, filename, num_frames=num_frames)
            try:
                async with state["lock"]:
                    res = pipe.analyze_video_frames(
                        frames,
                        aggregation=aggregation,
                        crop_mode=crop_mode,
                    )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return meta, res

        clean_rgb, meta = _validate_and_decode_upload(raw, filename or "upload.jpg")
        try:
            async with state["lock"]:
                # Preserve legacy image behavior for clients that previously supplied multi_crop (video-only).
                res = pipe.analyze_image(clean_rgb, crop_mode="center" if crop_mode == "multi_crop" else crop_mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return meta, res

    @app.post("/api/v1/analyze", response_model=AnalysisResponse)
    async def analyze(
        file: UploadFile = File(...),
        num_frames: int = Query(DEFAULT_VIDEO_NUM_FRAMES, ge=1, le=MAX_VIDEO_NUM_FRAMES),
        aggregation: str = Query("auto", pattern="^(auto|mean_logit|max_prob|majority_vote|temporal)$"),
        crop_mode: str = Query("center", pattern="^(center|multi_crop|region|human)$"),
    ) -> AnalysisResponse:
        meta, res = await _run_media_analysis(
            file,
            num_frames=num_frames,
            aggregation=aggregation,
            crop_mode=crop_mode,
        )
        return AnalysisResponse(metadata=meta, **res)

    @app.post("/api/v1/report")
    async def export_report(
        file: UploadFile = File(...),
        report_format: str = Query("html", pattern="^(html|json)$"),
        num_frames: int = Query(DEFAULT_VIDEO_NUM_FRAMES, ge=1, le=MAX_VIDEO_NUM_FRAMES),
        aggregation: str = Query("auto", pattern="^(auto|mean_logit|max_prob|majority_vote|temporal)$"),
        crop_mode: str = Query("center", pattern="^(center|multi_crop|region|human)$"),
    ) -> Response:
        meta, res = await _run_media_analysis(
            file,
            num_frames=num_frames,
            aggregation=aggregation,
            crop_mode=crop_mode,
        )
        full_payload = {"metadata": meta.model_dump(), **res}
        stem = Path(meta.filename).stem
        if report_format == "json":
            return Response(
                content=build_json_report(full_payload),
                media_type="application/json",
                headers={"Content-Disposition": f'attachment; filename="{stem}_mediatrace_report.json"'},
            )
        return HTMLResponse(
            content=build_html_report(full_payload),
            headers={"Content-Disposition": f'attachment; filename="{stem}_mediatrace_report.html"'},
        )

    return app


app = create_app()
