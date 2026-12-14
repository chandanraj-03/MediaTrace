"""Video frame extraction and validation utilities for group-of-frames inference."""

from __future__ import annotations

import os
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".avi", ".mkv"}
DEFAULT_VIDEO_NUM_FRAMES = 12
MAX_VIDEO_NUM_FRAMES = 32
MAX_VIDEO_FRAME_PIXELS = 40_000_000
_SEQUENTIAL_DECODE_CAP = 600


@dataclass(frozen=True)
class SampledFrame:
    """Single decoded RGB video frame paired with its source index and timestamp."""

    frame_index: int
    timestamp_sec: float
    image: Image.Image


def is_video_filename(filename: str | None) -> bool:
    """Return True if filename has a supported video extension."""
    if not filename:
        return False
    return Path(filename).suffix.lower() in ALLOWED_VIDEO_EXTENSIONS


def _compute_uniform_indices(total_frames: int, num_frames: int) -> list[int]:
    """Select up to `num_frames` uniformly spaced, deduplicated frame indices."""
    target = max(1, min(int(num_frames), MAX_VIDEO_NUM_FRAMES, total_frames))
    raw = np.linspace(0, total_frames - 1, num=target, dtype=int).tolist()
    seen: set[int] = set()
    unique: list[int] = []
    for idx in raw:
        if idx not in seen:
            seen.add(idx)
            unique.append(int(idx))
    return unique


def _sample_indices(total: int, count: int, jitter: bool) -> list[int]:
    if not jitter:
        return _compute_uniform_indices(total, count)
    n = min(total, count)
    return [random.randrange(i * total // n, (i + 1) * total // n) for i in range(n)]


def _bgr_to_pil_rgb(frame_bgr: np.ndarray) -> Image.Image:
    h, w = frame_bgr.shape[:2]
    if w <= 0 or h <= 0 or (w * h) > MAX_VIDEO_FRAME_PIXELS:
        raise ValueError(f"Invalid or oversized video frame dimensions: {w}x{h}")
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb, mode="RGB")


def extract_video_frames_from_path(
    video_path: Path | str,
    num_frames: int = DEFAULT_VIDEO_NUM_FRAMES,
    *, jitter: bool = False,
) -> tuple[list[SampledFrame], dict[str, Any]]:
    """Decode `num_frames` uniformly spaced RGB frames and metadata from a video file path."""
    path = Path(video_path)
    num_frames = max(1, min(int(num_frames), MAX_VIDEO_NUM_FRAMES))
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Invalid or unsupported video stream: {path.name}")

    try:
        reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        sampled: list[SampledFrame] = []
        actual_total_frames = reported_frames

        if reported_frames > 0:
            indices = _sample_indices(reported_frames, num_frames, jitter)
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                ts = pos_msec / 1000.0 if pos_msec > 0.0 else (idx / fps if fps > 0.0 else 0.0)
                pil_img = _bgr_to_pil_rgb(frame)
                if width <= 0 or height <= 0:
                    width, height = pil_img.size
                sampled.append(SampledFrame(frame_index=idx, timestamp_sec=round(ts, 3), image=pil_img))

        # Fallback to sequential scan when container lacks frame index or seeking failed
        if not sampled:
            # Count, reopen and decode selected frames. Never buffer hundreds of HD frames.
            cap.release()
            cap = cv2.VideoCapture(str(path))
            count = 0
            while count < _SEQUENTIAL_DECODE_CAP and cap.grab():
                count += 1
            if not count:
                raise ValueError("Could not decode any video frames from file.")
            cap.release()
            cap = cv2.VideoCapture(str(path))
            actual_total_frames = max(actual_total_frames, count)
            selected = set(_sample_indices(count, num_frames, jitter))
            for idx in range(count):
                if not cap.grab():
                    break
                if idx not in selected:
                    continue
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    continue
                img = _bgr_to_pil_rgb(frame)
                width, height = img.size
                ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                ts = ms / 1000 if ms > 0 else (idx / fps if fps > 0 else 0.0)
                sampled.append(SampledFrame(idx, round(ts, 3), img))
            if not sampled:
                raise ValueError("Could not retrieve any sampled frames.")

        duration_sec: float | None = None
        if fps > 0.0 and actual_total_frames > 0:
            duration_sec = round(actual_total_frames / fps, 3)
        elif sampled and sampled[-1].timestamp_sec > 0.0:
            duration_sec = round(sampled[-1].timestamp_sec, 3)

        fmt_label = path.suffix.lstrip(".").upper() or "MP4"
        file_size = path.stat().st_size if path.is_file() else 0
        meta = {
            "filename": path.name,
            "width": width,
            "height": height,
            "format": fmt_label,
            "file_size_bytes": int(file_size),
            "has_exif": False,
            "media_type": "video",
            "duration_sec": duration_sec,
            "fps": round(fps, 3) if fps > 0.0 else None,
            "total_frames": actual_total_frames if actual_total_frames > 0 else len(sampled),
            "sampled_frames": len(sampled),
        }
        return sampled, meta
    finally:
        cap.release()


def extract_video_frames_from_bytes(
    raw_bytes: bytes,
    filename: str = "upload.mp4",
    num_frames: int = DEFAULT_VIDEO_NUM_FRAMES,
) -> tuple[list[SampledFrame], dict[str, Any]]:
    """Decode `num_frames` uniformly spaced RGB frames and metadata from raw video bytes."""
    if not raw_bytes:
        raise ValueError("Empty video upload.")

    suffix = Path(filename or "upload.mp4").suffix.lower()
    if suffix not in ALLOWED_VIDEO_EXTENSIONS:
        suffix = ".mp4"

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        sampled, meta = extract_video_frames_from_path(tmp_path, num_frames=num_frames)
        meta["filename"] = Path(filename or "upload.mp4").name
        meta["file_size_bytes"] = len(raw_bytes)
        meta["format"] = suffix.lstrip(".").upper()
        return sampled, meta
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
