"""Bounded, native-resolution region coverage for portrait and general media.

The center view is the original checkpoint's input. Local views cover people
outside the center, including the upper portion of portrait-oriented photos.
An optional local OpenCV cascade adds actual face proposals; it is never used
as an authenticity classifier.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from preprocessing.image_preprocessing import DualStreamTransform


@dataclass(frozen=True)
class RegionView:
    name: str
    box: tuple[int, int, int, int]
    spatial: torch.Tensor
    frequency: torch.Tensor


class RegionSampler:
    """Original center + up to four local regions and two detected faces."""

    def __init__(self, cascade_path: Path | None = None) -> None:
        self.transform = DualStreamTransform(is_train=False)
        self.detector = None
        if cascade_path is not None:
            detector = cv2.CascadeClassifier(str(cascade_path))
            if detector.empty():
                raise ValueError(f"Cannot load face cascade: {cascade_path}")
            self.detector = detector

    @staticmethod
    def _square_box(w: int, h: int, cx: float, cy: float, side: int) -> tuple[int, int, int, int]:
        side = min(max(1, side), w, h)
        x = min(max(0, round(cx - side / 2)), w - side)
        y = min(max(0, round(cy - side / 2)), h - side)
        return x, y, x + side, y + side

    def _faces(self, img: Image.Image) -> list[tuple[int, int, int, int]]:
        if self.detector is None:
            return []
        w, h = img.size
        scale = min(1.0, 960 / max(w, h))
        resized = img.resize((max(1, round(w * scale)), max(1, round(h * scale))))
        gray = cv2.cvtColor(np.asarray(resized), cv2.COLOR_RGB2GRAY)
        boxes = self.detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
        return [tuple(round(float(v) / scale) for v in box) for box in sorted(boxes, key=lambda b: -b[2]*b[3])[:2]]

    def __call__(self, image: Image.Image) -> list[RegionView]:
        img = image.convert("RGB")
        w, h = img.size
        sp, fq = self.transform(img)
        views = [RegionView("center_context", (0, 0, w, h), sp, fq)]
        seen = {(0, 0, w, h)}
        short = min(w, h)

        def add(name: str, box: tuple[int, int, int, int]) -> None:
            if box not in seen:
                seen.add(box)
                sp_region, fq_region = self.transform(img.crop(box))
                views.append(RegionView(name, box, sp_region, fq_region))

        # Faces get first priority; the image-trained model still supplies every logit.
        for idx, (x, y, fw, fh) in enumerate(self._faces(img)):
            add(f"face_{idx+1}", self._square_box(w, h, x+fw/2, y+fh/2, max(224, round(max(fw, fh)*1.7))))

        if short < 224:
            # Avoid creating additional mostly-reflect-padded evidence from tiny images.
            return views
        # Large contextual tiles; FFT operates on native pixels within each tile.
        side = max(224, round(short * 0.72))
        if h > w * 1.25:
            locations = [(0.5, 0.18), (0.5, 0.42), (0.5, 0.65), (0.5, 0.86)]
        elif w > h * 1.25:
            locations = [(0.18, 0.5), (0.42, 0.5), (0.65, 0.5), (0.86, 0.5)]
        else:
            locations = [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]
        for idx, (cx, cy) in enumerate(locations):
            add(f"region_{idx+1}", self._square_box(w, h, w*cx, h*cy, side))
        return views


def aggregate_region_logits(logits: np.ndarray, names: list[str], local_weight: float = 0.5) -> float:
    """Blend center and local evidence; don't use an uncalibrated maximum."""
    if len(logits) != len(names) or not len(logits):
        raise ValueError("Region logits and names must be aligned and nonempty")
    if not 0 <= local_weight <= 1:
        raise ValueError("local_weight must be in [0, 1]")
    if len(logits) == 1:
        return float(logits[0])
    faces = [i for i, name in enumerate(names) if name.startswith("face_")]
    tiles = [i for i, name in enumerate(names) if name.startswith("region_")]
    groups = [float(np.mean(logits[ids])) for ids in (faces, tiles) if ids]
    local = float(np.mean(groups)) if groups else float(np.mean(logits[1:]))
    return (1-local_weight)*float(logits[0]) + local_weight*local
