"""Compatibility model for the project's previously trained Option B human/multidomain checkpoint.

This is deliberately an independent expert, not unvalidated score fusion with Option C.
Layer names, native crop, and grayscale FFT match that saved checkpoint.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet50
from torchvision.transforms import functional as TF
from PIL import Image

from preprocessing.image_preprocessing import IMAGENET_MEAN, IMAGENET_STD


def _block(in_c: int, out_c: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(in_c, out_c, 3, padding=1, bias=False), nn.GroupNorm(8, out_c), nn.GELU(),
                         nn.Conv2d(out_c, out_c, 3, padding=1, bias=False), nn.GroupNorm(8, out_c), nn.GELU(), nn.MaxPool2d(2))


class _CNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = resnet50(weights=None)
        self.backbone.fc = nn.Identity()
        self.projector = nn.Sequential(nn.Linear(2048, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projector(self.backbone(x))


class _Frequency(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(_block(1, 32), _block(32, 64), _block(64, 128), _block(128, 256),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.35))

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(rgb.device.type, enabled=False):
            x = rgb.float()
            gray = 0.299*x[:, 0:1] + 0.587*x[:, 1:2] + 0.114*x[:, 2:3]
            spectrum = torch.log1p(torch.abs(torch.fft.fftshift(torch.fft.fft2(gray, norm="ortho"), dim=(-2, -1))))
            spectrum = (spectrum - spectrum.mean(dim=(-2, -1), keepdim=True)) / spectrum.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        return self.net(spectrum)


class HumanExpert(nn.Module):
    """CNN + FFT specialist trained on mixed GenImage and local face images."""
    def __init__(self) -> None:
        super().__init__()
        self.cnn_encoder = _CNN()
        self.freq_encoder = _Frequency()
        self.cnn_norm = nn.LayerNorm(256)
        self.freq_norm = nn.LayerNorm(256)
        self.fusion_head = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.4), nn.Linear(256, 1))

    def forward(self, x: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
        return self.fusion_head(torch.cat([self.cnn_norm(self.cnn_encoder(x)), self.freq_norm(self.freq_encoder(rgb))], dim=-1))

    @classmethod
    def from_checkpoint(cls, path: Path, device: torch.device) -> HumanExpert:
        model = cls()
        payload = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(payload["model_state_dict"], strict=True)
        return model.to(device).eval()


def human_expert_transform(image: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact evaluation transform from the trained Option B model (paired native center crop)."""
    img = image.convert("RGB")
    w, h = img.size
    if min(w, h) < 224:
        scale = 224 / min(w, h)
        img = img.resize((max(224, round(w*scale)), max(224, round(h*scale))), Image.Resampling.BICUBIC)
    raw = TF.to_tensor(TF.center_crop(img, [224, 224]))
    return TF.normalize(raw, IMAGENET_MEAN, IMAGENET_STD), raw
