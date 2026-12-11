"""Branch C: Frequency-domain Spectral CNN (GroupNorm) + 1D RAPS extractor."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

from preprocessing.fft_processing import FFTFeatureExtractor


def _spectral_conv_block(in_ch: int, out_ch: int, num_groups: int, pool: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.GroupNorm(num_groups, out_ch),
        nn.GELU(),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    else:
        layers.append(nn.AdaptiveAvgPool2d(1))
    return nn.Sequential(*layers)


class FrequencyBranch(nn.Module):
    """Independent frequency branch processing 2D FFT log-magnitude and 1D RAPS."""

    def __init__(
        self,
        patch_size: int = 224,
        raps_bins: int = 112,
        proj_dim: int = 256,
        raps_hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.fft_extractor = FFTFeatureExtractor(patch_size=patch_size, raps_bins=raps_bins)
        self.stages = nn.ModuleList([
            _spectral_conv_block(4, 32, num_groups=8, pool=True),
            _spectral_conv_block(32, 64, num_groups=8, pool=True),
            _spectral_conv_block(64, 128, num_groups=16, pool=True),
            _spectral_conv_block(128, 192, num_groups=16, pool=False),
        ])
        self.raps_mlp = nn.Sequential(
            nn.Linear(raps_bins, raps_hidden_dim),
            nn.LayerNorm(raps_hidden_dim),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(192 + raps_hidden_dim, proj_dim),
            nn.LayerNorm(proj_dim),
        )
        self._fully_frozen = False

    def train(self, mode: bool = True) -> FrequencyBranch:
        super().train(False if self._fully_frozen else mode)
        return self

    def set_trainable_mode(
        self,
        mode: Literal["full", "frozen", "top_only"],
        unfreeze_top_blocks: int = 1,
    ) -> None:
        """Configure trainable parameters for standalone, Stage 1 frozen, or Stage 2 unfreeze."""
        if mode == "frozen":
            self._fully_frozen = True
            for p in self.parameters():
                p.requires_grad = False
            super().train(False)
            return

        self._fully_frozen = False
        for p in self.proj.parameters():
            p.requires_grad = True
        for p in self.raps_mlp.parameters():
            p.requires_grad = True

        if mode == "full":
            for p in self.stages.parameters():
                p.requires_grad = True
        elif mode == "top_only":
            for p in self.stages.parameters():
                p.requires_grad = False
            for blk in self.stages[-unfreeze_top_blocks:]:
                for p in blk.parameters():
                    p.requires_grad = True
        else:
            raise ValueError(f"Unsupported frequency trainable mode: {mode}")

    def forward_with_spectra(self, x_freq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(proj_feat, spec_2d, raps_1d)` for training and explainability."""
        spec_2d, raps_1d = self.fft_extractor(x_freq)
        h = spec_2d
        for stage in self.stages:
            h = stage(h)
        conv_feat = h.flatten(1)
        raps_feat = self.raps_mlp(raps_1d)
        feat = self.proj(torch.cat([conv_feat, raps_feat], dim=1))
        return feat, spec_2d, raps_1d

    def forward(self, x_freq: torch.Tensor) -> torch.Tensor:
        feat, _, _ = self.forward_with_spectra(x_freq)
        return feat
