"""Dual-stream spatial + native-crop/reflect-pad preprocessing and robustness perturbations."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.transforms import functional as TF

# Guard against decompression bombs while supporting legitimate multi-megapixel inputs
Image.MAX_IMAGE_PIXELS = 40_000_000

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_rgb_image_stripped(path: Path | str) -> tuple[Image.Image, dict[str, object]]:
    """Load an image, apply EXIF orientation, strip metadata, and return RGB + safe info."""
    with Image.open(path) as img:
        orig_format = img.format or Path(path).suffix.lstrip(".").upper() or "UNKNOWN"
        orig_w, orig_h = img.size
        has_exif = bool(img.info.get("exif"))
        oriented = ImageOps.exif_transpose(img)
        rgb = oriented.convert("RGB")
        # Recreate clean Image from pixel data so no EXIF/ICC/comments persist downstream
        clean = Image.frombytes("RGB", rgb.size, rgb.tobytes())
    meta = {
        "width": orig_w,
        "height": orig_h,
        "format": orig_format,
        "has_exif": has_exif,
    }
    return clean, meta


def apply_jpeg_compression(img: Image.Image, quality: int) -> Image.Image:
    """Re-encode an RGB PIL image in memory at the specified JPEG quality."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB")


def apply_resize_perturbation(
    img: Image.Image,
    scale: float,
    interpolation: str = "bilinear",
) -> Image.Image:
    """Downscale by `scale` then restore original dimensions to simulate resizing artifacts."""
    w, h = img.size
    resamp = Image.Resampling.BICUBIC if interpolation == "bicubic" else Image.Resampling.BILINEAR
    down_w = max(8, int(round(w * scale)))
    down_h = max(8, int(round(h * scale)))
    small = img.resize((down_w, down_h), resample=resamp)
    return small.resize((w, h), resample=resamp)


def apply_gaussian_noise(img: Image.Image, sigma: float, seed: int = 42) -> Image.Image:
    """Add deterministic zero-mean Gaussian noise (sigma in [0, 1] pixel range)."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    rng = np.random.default_rng(seed)
    noisy = np.clip(arr + rng.normal(0.0, sigma, size=arr.shape).astype(np.float32), 0.0, 1.0)
    return Image.fromarray((noisy * 255.0).round().astype(np.uint8), mode="RGB")


def apply_center_crop_perturbation(img: Image.Image, fraction: float) -> Image.Image:
    """Center-crop to `fraction` of width and height without resizing (native content retained)."""
    w, h = img.size
    crop_w = max(16, int(round(w * fraction)))
    crop_h = max(16, int(round(h * fraction)))
    left = (w - crop_w) // 2
    top = (h - crop_h) // 2
    return img.crop((left, top, left + crop_w, top + crop_h))


class PerturbationTransform:
    """Picklable robustness perturbation callable compatible with Windows DataLoader workers."""

    def __init__(self, name: str, param: float | int | None, interp: str = "bilinear") -> None:
        self.name = name
        self.param = param
        self.interp = interp

    def __call__(self, im: Image.Image, idx: int) -> Image.Image:
        if self.name == "jpeg":
            return apply_jpeg_compression(im, int(self.param))  # type: ignore[arg-type]
        if self.name == "resize":
            return apply_resize_perturbation(im, float(self.param), interpolation=self.interp)  # type: ignore[arg-type]
        if self.name == "noise":
            return apply_gaussian_noise(im, float(self.param), seed=10_000 + idx)  # type: ignore[arg-type]
        if self.name == "crop":
            return apply_center_crop_perturbation(im, float(self.param))  # type: ignore[arg-type]
        raise ValueError(f"Unsupported perturbation type: {self.name}")


def build_perturbation_fn(name: str | None, param: float | int | None, interp: str = "bilinear") -> Callable[[Image.Image, int], Image.Image] | None:
    """Construct a reproducible, picklable robustness perturbation callback `(img, idx) -> img`."""
    if not name or name == "clean":
        return None
    if name not in {"jpeg", "resize", "noise", "crop"}:
        raise ValueError(f"Unsupported perturbation type: {name}")
    return PerturbationTransform(name=name, param=param, interp=interp)


def _extract_native_or_reflect_patch(
    img: Image.Image,
    patch_size: int = 224,
    is_train: bool = False,
) -> Image.Image:
    """Return a `patch_size x patch_size` crop without resampling; reflect-pad if smaller."""
    w, h = img.size
    if w < patch_size or h < patch_size:
        pad_w = max(0, patch_size - w)
        pad_h = max(0, patch_size - h)
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        arr = np.asarray(img, dtype=np.uint8)
        # Use reflect when dim > 1, edge fallback for pathological 1px images
        mode = "reflect" if (w > 1 and h > 1) else "edge"
        padded = np.pad(arr, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), mode=mode)
        img = Image.fromarray(padded, mode="RGB")
        w, h = img.size

    if w == patch_size and h == patch_size:
        return img

    if is_train:
        i, j, th, tw = transforms.RandomCrop.get_params(img, output_size=(patch_size, patch_size))
        return TF.crop(img, i, j, th, tw)
    return TF.center_crop(img, [patch_size, patch_size])


class DualStreamTransform:
    """Produce spatial (ImageNet-normalized) and frequency ([0, 1] native-crop) tensors."""

    def __init__(
        self,
        input_size: int = 224,
        eval_resize_short_edge: int = 256,
        is_train: bool = False,
        align_crops: bool = False,
    ) -> None:
        self.align_crops = align_crops
        self.input_size = input_size
        self.eval_resize_short_edge = eval_resize_short_edge
        self.is_train = is_train

        if is_train:
            self.spatial_geom = transforms.Compose([
                transforms.Resize(eval_resize_short_edge, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.RandomCrop(input_size),
            ])
        else:
            self.spatial_geom = transforms.Compose([
                transforms.Resize(eval_resize_short_edge, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(input_size),
            ])

        self.to_imagenet = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __call__(self, img: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        # Apply horizontal flip consistently across both streams during training
        if self.is_train and torch.rand(1).item() < 0.5:
            img = TF.hflip(img)

        if self.is_train and self.align_crops:
            # Both streams see the same subject. Preserve the original pixel spacing for FFT.
            resized = TF.resize(img, self.eval_resize_short_edge, interpolation=transforms.InterpolationMode.BILINEAR)
            size = self.input_size
            i, j, _, _ = transforms.RandomCrop.get_params(resized, (size, size))
            spatial = TF.crop(resized, i, j, size, size)
            cx = (j + size / 2) * img.width / resized.width
            cy = (i + size / 2) * img.height / resized.height
            x = max(0, min(round(cx - size / 2), img.width - size))
            y = max(0, min(round(cy - size / 2), img.height - size))
            patch = img.crop((x, y, min(x + size, img.width), min(y + size, img.height)))
            native = _extract_native_or_reflect_patch(patch, size)
            return self.to_imagenet(spatial), TF.to_tensor(native)

        spatial_img = self.spatial_geom(img)
        x_spatial = self.to_imagenet(spatial_img)

        freq_patch = _extract_native_or_reflect_patch(
            img,
            patch_size=self.input_size,
            is_train=self.is_train,
        )
        x_freq = TF.to_tensor(freq_patch)
        return x_spatial, x_freq


def extract_multi_crop_tensors(
    img: Image.Image,
    input_size: int = 224,
    eval_resize_short_edge: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return 5-crop `[5, 3, 224, 224]` spatial + native-patch frequency tensors."""
    resized = TF.resize(
        img,
        eval_resize_short_edge,
        interpolation=transforms.InterpolationMode.BILINEAR,
    )
    sp_crops = TF.five_crop(resized, [input_size, input_size])
    normalize = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    x_spatial = torch.stack([normalize(c) for c in sp_crops], dim=0)

    w, h = img.size
    if w < input_size or h < input_size:
        padded = _extract_native_or_reflect_patch(img, patch_size=input_size, is_train=False)
        fq_crops = (padded,) * 5
    else:
        fq_crops = TF.five_crop(img, [input_size, input_size])
    x_freq = torch.stack([TF.to_tensor(c) for c in fq_crops], dim=0)
    return x_spatial, x_freq
