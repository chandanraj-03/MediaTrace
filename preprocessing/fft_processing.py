"""On-the-fly 2D Hann-windowed FFT log-magnitude and 1D RAPS extractor."""

from __future__ import annotations

import torch
import torch.nn as nn


class FFTFeatureExtractor(nn.Module):
    """Compute centered 2D log-magnitude FFT maps (4-ch RGB+Y) and 1D RAPS profiles on GPU/CPU."""

    def __init__(self, patch_size: int = 224, raps_bins: int = 112) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.raps_bins = raps_bins

        w = torch.hann_window(patch_size, periodic=False)
        hann_2d = (w[:, None] * w[None, :]).view(1, 1, patch_size, patch_size)
        self.register_buffer("hann", hann_2d, persistent=False)

        c = patch_size // 2
        yy, xx = torch.meshgrid(
            torch.arange(patch_size) - c,
            torch.arange(patch_size) - c,
            indexing="ij",
        )
        radius = torch.sqrt(xx.float() ** 2 + yy.float() ** 2).long().clamp(max=raps_bins - 1)
        self.register_buffer("radius_idx", radius.view(-1), persistent=False)

        counts = torch.bincount(self.radius_idx, minlength=raps_bins).float().clamp_min(1.0)
        self.register_buffer("radius_counts", counts.view(1, raps_bins), persistent=False)

    def forward(self, x_rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract normalized `[B, 4, H, W]` log-magnitude spectra and `[B, raps_bins]` 1D RAPS."""
        device_type = "cuda" if x_rgb.is_cuda else "cpu"
        with torch.amp.autocast(device_type, enabled=False):
            x32 = x_rgb.float()
            lum = 0.299 * x32[:, 0:1] + 0.587 * x32[:, 1:2] + 0.114 * x32[:, 2:3]
            four_ch = torch.cat([x32, lum], dim=1)
            four_ch = four_ch - four_ch.mean(dim=(-2, -1), keepdim=True)
            windowed = four_ch * self.hann

            fft_shifted = torch.fft.fftshift(
                torch.fft.fft2(windowed, norm="ortho"),
                dim=(-2, -1),
            )
            log_mag = torch.log1p(torch.abs(fft_shifted))
            mean = log_mag.mean(dim=(-2, -1), keepdim=True)
            std = log_mag.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
            spec_2d = (log_mag - mean) / std

            # 1D Radially Averaged Power Spectrum on luminance channel (index 3)
            bsz = spec_2d.shape[0]
            lum_flat = spec_2d[:, 3].reshape(bsz, -1)
            raps_1d = torch.zeros((bsz, self.raps_bins), device=spec_2d.device, dtype=spec_2d.dtype)
            raps_1d.scatter_add_(1, self.radius_idx.unsqueeze(0).expand_as(lum_flat), lum_flat)
            raps_1d = raps_1d / self.radius_counts

        return spec_2d, raps_1d
