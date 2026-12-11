"""Phase 1 hardware, CUDA, disk, and FP16 VRAM verification for MediaTrace Option C."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50


ROOT = Path(__file__).resolve().parent.parent


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_system_memory_gb() -> dict[str, float] | None:
    """Query physical RAM on Windows via GlobalMemoryStatusEx."""
    if os.name != "nt":
        return None
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    gb = 1024**3
    return {
        "total_gb": round(status.ullTotalPhys / gb, 2),
        "available_gb": round(status.ullAvailPhys / gb, 2),
    }


def get_disk_usage_gb(paths: list[Path]) -> dict[str, dict[str, float]]:
    """Report total and free disk space in GB for unique drive anchors."""
    gb = 1024**3
    seen_anchors: set[str] = set()
    usage: dict[str, dict[str, float]] = {}
    for p in paths:
        anchor = str(p.resolve().anchor or p.resolve())
        if anchor in seen_anchors or not p.exists():
            continue
        seen_anchors.add(anchor)
        try:
            du = shutil.disk_usage(p)
            usage[anchor] = {
                "total_gb": round(du.total / gb, 2),
                "free_gb": round(du.free / gb, 2),
            }
        except OSError as exc:
            usage[anchor] = {"error": str(exc)}  # type: ignore[dict-item]
    return usage


class _SpectralProbeCNN(nn.Module):
    """Lightweight GroupNorm 2D FFT + 1D RAPS probe matching Branch C design."""

    def __init__(self, proj_dim: int = 256) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, 128),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 192, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, 192),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.raps_mlp = nn.Sequential(
            nn.Linear(112, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(192 + 64, proj_dim),
            nn.LayerNorm(proj_dim),
        )
        self.register_buffer("hann", self._make_hann(224), persistent=False)
        self.register_buffer("radius_idx", self._make_radius_idx(224), persistent=False)

    @staticmethod
    def _make_hann(size: int) -> torch.Tensor:
        w = torch.hann_window(size, periodic=False)
        return (w[:, None] * w[None, :]).view(1, 1, size, size)

    @staticmethod
    def _make_radius_idx(size: int) -> torch.Tensor:
        c = size // 2
        yy, xx = torch.meshgrid(torch.arange(size) - c, torch.arange(size) - c, indexing="ij")
        r = torch.sqrt(xx.float() ** 2 + yy.float() ** 2).long().clamp(max=(size // 2) - 1)
        return r.view(-1)

    def forward_features(self, x_rgb: torch.Tensor) -> torch.Tensor:
        # Compute FFT in FP32 for numerical stability under AMP
        with torch.amp.autocast("cuda", enabled=False):
            x32 = x_rgb.float()
            y = 0.299 * x32[:, 0:1] + 0.587 * x32[:, 1:2] + 0.114 * x32[:, 2:3]
            four_ch = torch.cat([x32, y], dim=1)
            four_ch = four_ch - four_ch.mean(dim=(-2, -1), keepdim=True)
            windowed = four_ch * self.hann
            mag = torch.log1p(torch.abs(torch.fft.fftshift(torch.fft.fft2(windowed, norm="ortho"), dim=(-2, -1))))
            std = mag.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
            spec = (mag - mag.mean(dim=(-2, -1), keepdim=True)) / std

            # Fast 1D RAPS on luminance channel (channel index 3)
            lum_flat = spec[:, 3].reshape(spec.shape[0], -1)
            raps = torch.zeros((spec.shape[0], 112), device=spec.device, dtype=spec.dtype)
            counts = torch.bincount(self.radius_idx, minlength=112).float().clamp_min(1.0)
            raps.scatter_add_(1, self.radius_idx.unsqueeze(0).expand_as(lum_flat), lum_flat)
            raps = raps / counts.unsqueeze(0)

        c_feat = self.conv(spec).flatten(1)
        r_feat = self.raps_mlp(raps)
        return self.proj(torch.cat([c_feat, r_feat], dim=1))


class _CombinedProbeModel(nn.Module):
    """Combined 3-branch stress-test model mirroring Option C."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        weights = "IMAGENET1K_V2" if pretrained else None
        cnn = resnet50(weights=weights)
        cnn.fc = nn.Identity()
        self.cnn = cnn
        self.cnn_proj = nn.Sequential(nn.Linear(2048, 256), nn.LayerNorm(256))

        self.vit = timm.create_model(
            "vit_tiny_patch16_224",
            pretrained=pretrained,
            num_classes=0,
            drop_path_rate=0.1,
        )
        self.vit_proj = nn.Sequential(nn.Linear(192, 256), nn.LayerNorm(256))
        self.freq = _SpectralProbeCNN(proj_dim=256)
        self.head = nn.Sequential(
            nn.LayerNorm(768),
            nn.Linear(768, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    def forward(self, x_spatial: torch.Tensor, x_freq: torch.Tensor) -> torch.Tensor:
        f_cnn = F.normalize(self.cnn_proj(self.cnn(x_spatial)), p=2, dim=-1)
        f_vit = F.normalize(self.vit_proj(self.vit(x_spatial)), p=2, dim=-1)
        f_freq = F.normalize(self.freq.forward_features(x_freq), p=2, dim=-1)
        return self.head(torch.cat([f_cnn, f_vit, f_freq], dim=-1))


class _SingleBranchWrapper(nn.Module):
    """Wrap a standalone feature extractor with a binary classification head."""

    def __init__(self, backbone: nn.Module, feat_dim: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(feat_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone.forward_features(x) if hasattr(self.backbone, "forward_features") and isinstance(self.backbone, _SpectralProbeCNN) else self.backbone(x)
        return self.head(feat)


def benchmark_model(
    name: str,
    model_fn: Any,
    batch_size: int,
    dual_input: bool = False,
    steps: int = 3,
) -> dict[str, Any]:
    """Run FP16 forward + backward + AdamW step and capture peak VRAM."""
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = model_fn().to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    criterion = nn.BCEWithLogitsLoss()

    x1 = torch.randn((batch_size, 3, 224, 224), device=device)
    x2 = torch.rand((batch_size, 3, 224, 224), device=device) if dual_input else None
    y = torch.randint(0, 2, (batch_size, 1), device=device, dtype=torch.float32)

    times_ms: list[float] = []
    for _ in range(steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            logits = model(x1, x2) if dual_input else model(x1)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    mb = 1024**2
    params_total = sum(p.numel() for p in model.parameters())
    result = {
        "model": name,
        "batch_size": batch_size,
        "params_millions": round(params_total / 1e6, 2),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated(device) / mb, 1),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved(device) / mb, 1),
        "mean_step_ms": round(sum(times_ms) / len(times_ms), 1),
    }

    del model, optimizer, scaler, x1, x2, y, logits, loss
    torch.cuda.empty_cache()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify CUDA, disk, dataset paths, and FP16 VRAM budget")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--pretrained", action="store_true", help="Download/load pretrained ImageNet weights during probe")
    parser.add_argument("--out-json", type=Path, default=ROOT / "reports" / "phase1_env_report.json")
    args = parser.parse_args()

    manifest_csv = ROOT / "datasets" / "manifests" / "genimage_clean_manifest.csv"
    clean_root = ROOT / "datasets" / "processed" / "genimage_clean"

    report: dict[str, Any] = {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "timm_version": timm.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "system_memory": get_system_memory_gb(),
        "disk_usage": get_disk_usage_gb([ROOT, Path("C:/")]),
        "dataset_paths": {
            "manifest_exists": manifest_csv.exists(),
            "processed_root_exists": clean_root.exists(),
        },
        "vram_benchmarks": [],
    }

    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available in PyTorch.", file=sys.stderr)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 1

    props = torch.cuda.get_device_properties(0)
    report["gpu"] = {
        "name": props.name,
        "total_vram_mb": round(props.total_memory / (1024**2), 1),
        "compute_capability": f"{props.major}.{props.minor}",
    }

    def make_resnet() -> nn.Module:
        m = resnet50(weights="IMAGENET1K_V2" if args.pretrained else None)
        m.fc = nn.Linear(2048, 1)
        return m

    def make_vit() -> nn.Module:
        m = timm.create_model("vit_tiny_patch16_224", pretrained=args.pretrained, num_classes=0)
        return _SingleBranchWrapper(m, 192)

    def make_freq() -> nn.Module:
        return _SingleBranchWrapper(_SpectralProbeCNN(256), 256)

    def make_combined() -> nn.Module:
        return _CombinedProbeModel(pretrained=args.pretrained)

    for bs in args.batch_sizes:
        report["vram_benchmarks"].append(benchmark_model("ResNet50", make_resnet, bs))
        report["vram_benchmarks"].append(benchmark_model("ViT-Tiny", make_vit, bs))
        report["vram_benchmarks"].append(benchmark_model("Spectral_RAPS_CNN", make_freq, bs))
        report["vram_benchmarks"].append(
            benchmark_model("OptionC_Combined_3Branch", make_combined, bs, dual_input=True)
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
