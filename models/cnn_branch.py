"""Branch A: Pretrained ResNet50 local visual feature extractor with Grad-CAM support."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50


def _freeze_module(module: nn.Module) -> None:
    for param in module.parameters():
        param.requires_grad = False


class CNNBranch(nn.Module):
    """ResNet50 feature extractor projecting 2048-d representations to `proj_dim`."""

    def __init__(
        self,
        pretrained: bool = True,
        proj_dim: int = 256,
        freeze_bn: bool = True,
    ) -> None:
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet50(weights=weights)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.proj = nn.Sequential(
            nn.Linear(2048, proj_dim),
            nn.LayerNorm(proj_dim),
        )
        self.freeze_bn = freeze_bn
        self._fully_frozen = False
        self._apply_bn_freeze()

    def _apply_bn_freeze(self) -> None:
        """Keep BatchNorm2d layers in eval mode when micro-batch training or frozen."""
        if not (self.freeze_bn or self._fully_frozen):
            return
        for mod in self.backbone.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()
                for param in mod.parameters():
                    param.requires_grad = False

    def train(self, mode: bool = True) -> CNNBranch:
        super().train(mode)
        if self._fully_frozen:
            self.backbone.eval()
            self.proj.eval()
        else:
            self._apply_bn_freeze()
        return self

    def target_gradcam_layer(self) -> nn.Module:
        """Return final ResNet bottleneck block used for Grad-CAM."""
        return self.backbone.layer4[-1]

    def set_trainable_mode(self, mode: Literal["full", "frozen", "top_only"]) -> None:
        """Configure trainable parameters for standalone, Stage 1 frozen, or Stage 2 unfreeze."""
        if mode == "frozen":
            self._fully_frozen = True
            _freeze_module(self.backbone)
            _freeze_module(self.proj)
            self.eval()
            return

        self._fully_frozen = False
        for param in self.proj.parameters():
            param.requires_grad = True

        if mode == "full":
            for param in self.backbone.parameters():
                param.requires_grad = True
        elif mode == "top_only":
            _freeze_module(self.backbone)
            for param in self.backbone.layer4.parameters():
                param.requires_grad = True
        else:
            raise ValueError(f"Unsupported CNN trainable mode: {mode}")

        self._apply_bn_freeze()

    def forward(self, x_spatial: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x_spatial)
        return self.proj(feats)
