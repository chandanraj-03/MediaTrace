"""Pydantic request/response schemas for the MediaTrace FastAPI service."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    temporal_model_loaded: bool = False
    human_model_loaded: bool = False
    checkpoint: str
    device: str
    active_branches: list[str]


class ImageMetadataResponse(BaseModel):
    filename: str
    width: int
    height: int
    format: str
    file_size_bytes: int
    has_exif: bool
    media_type: str = "image"
    duration_sec: float | None = None
    fps: float | None = None
    total_frames: int | None = None
    sampled_frames: int | None = None


class FrameAnalysisItem(BaseModel):
    frame_index: int
    timestamp_sec: float
    prediction: str
    ai_probability_raw: float
    ai_probability_calibrated: float
    confidence: float
    raw_logit: float
    is_representative: bool = False
    thumbnail_b64: str | None = None


class AnalysisResponse(BaseModel):
    prediction: str
    ai_probability_raw: float
    ai_probability_calibrated: float
    confidence: float
    decision_threshold: float
    temperature: float
    raw_logit: float
    active_branches: list[str]
    metadata: ImageMetadataResponse
    visuals_png_b64: dict[str, str]
    caveats: list[str]
    media_type: str = "image"
    aggregation_method: str | None = None
    representative_frame_index: int | None = None
    frame_results: list[FrameAnalysisItem] = Field(default_factory=list)
    model_version: str = Field(default="mediatrace-option-c-v1")
    primary_model: str | None = None
    analysis_mode: str | None = None
    calibration_scope: str | None = None
    region_evidence: list[dict] = Field(default_factory=list)
    secondary_assessment: dict | None = None
