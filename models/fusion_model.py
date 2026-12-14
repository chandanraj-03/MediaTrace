"""Modular multi-branch architecture supporting Exp 1-7 seamlessly."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from models.classification_head import FusionClassificationHead
from models.cnn_branch import CNNBranch
from models.frequency_branch import FrequencyBranch
from models.vit_branch import ViTBranch

VALID_BRANCHES = ("cnn", "vit", "frequency")


class MediaTraceModel(nn.Module):
    """Configurable 1-, 2-, or 3-branch forensics model with L2-normalized fusion."""

    def __init__(
        self,
        active_branches: Sequence[str] = ("cnn", "vit", "frequency"),
        pretrained: bool = True,
        proj_dim: int = 256,
        hidden_dim: int = 256,
        dropout: float = 0.3,
        freeze_cnn_bn: bool = True,
        vit_drop_path: float = 0.1,
        l2_normalize: bool = True,
        use_gradient_checkpointing: bool = False,
        branch_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        branches = tuple(active_branches)
        if not branches or any(b not in VALID_BRANCHES for b in branches):
            raise ValueError(f"active_branches must be a non-empty subset of {VALID_BRANCHES}, got {branches}")

        if not 0 <= branch_dropout <= 1:
            raise ValueError("branch_dropout must be in [0, 1]")
        self.branch_dropout = branch_dropout
        self.active_branches = branches
        self.proj_dim = proj_dim
        self.l2_normalize = l2_normalize
        self.use_gradient_checkpointing = use_gradient_checkpointing

        self.branches = nn.ModuleDict()
        if "cnn" in branches:
            self.branches["cnn"] = CNNBranch(
                pretrained=pretrained,
                proj_dim=proj_dim,
                freeze_bn=freeze_cnn_bn,
            )
        if "vit" in branches:
            self.branches["vit"] = ViTBranch(
                pretrained=pretrained,
                proj_dim=proj_dim,
                drop_path_rate=vit_drop_path,
            )
        if "frequency" in branches:
            self.branches["frequency"] = FrequencyBranch(proj_dim=proj_dim)

        self.head = FusionClassificationHead(
            in_dim=proj_dim * len(branches),
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def _run_branch(self, name: str, x: torch.Tensor) -> torch.Tensor:
        mod = self.branches[name]
        if self.use_gradient_checkpointing and self.training and any(p.requires_grad for p in mod.parameters()):
            return checkpoint(mod, x, use_reentrant=False)
        return mod(x)

    def extract_branch_features(
        self,
        x_spatial: torch.Tensor,
        x_freq: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute (optionally L2-normalized) feature vectors for all active branches."""
        feats: dict[str, torch.Tensor] = {}
        for name in VALID_BRANCHES:
            if name not in self.branches:
                continue
            inp = x_freq if name == "frequency" else x_spatial
            vec = self._run_branch(name, inp)
            if self.l2_normalize:
                vec = F.normalize(vec, p=2, dim=-1)
            feats[name] = vec
        return feats

    def forward_with_details(
        self,
        x_spatial: torch.Tensor,
        x_freq: torch.Tensor,
    ) -> dict[str, object]:
        """Return binary logits alongside per-branch normalized embeddings."""
        feats = self.extract_branch_features(x_spatial, x_freq)
        ordered = [feats[name] for name in VALID_BRANCHES if name in feats]
        # Occasionally withhold one whole branch during image adaptation.
        # Never drop all evidence or change the evaluation/checkpoint layout.
        if self.training and self.branch_dropout and len(ordered) > 1:
            features = torch.stack(ordered, dim=1)
            selected = torch.randint(len(ordered), (len(features), 1), device=features.device)
            drop = torch.rand_like(selected, dtype=torch.float32) < self.branch_dropout
            mask = (torch.arange(len(ordered), device=features.device) == selected) & drop
            fused = features.masked_fill(mask.unsqueeze(-1), 0).flatten(1)
        else:
            fused = torch.cat(ordered, dim=-1)
        logits = self.head(fused)
        return {"logits": logits, "branch_features": feats, "fused_features": fused}

    def forward(self, x_spatial: torch.Tensor, x_freq: torch.Tensor) -> torch.Tensor:
        return self.forward_with_details(x_spatial, x_freq)["logits"]  # type: ignore[return-value]

    def load_stage0_branches(self, branch_checkpoints: dict[str, Path]) -> None:
        """Load matching-seed Stage 0 branch weights into this fusion model."""
        for name, ckpt_path in branch_checkpoints.items():
            if name not in self.branches:
                continue
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            state = payload["model_state_dict"] if "model_state_dict" in payload else payload
            prefix = f"branches.{name}."
            branch_state = {
                k[len(prefix) :]: v
                for k, v in state.items()
                if k.startswith(prefix)
            }
            if not branch_state:
                raise KeyError(f"No keys with prefix '{prefix}' found in {ckpt_path}")
            self.branches[name].load_state_dict(branch_state, strict=True)

    def configure_stage(
        self,
        stage: Literal["standalone", "stage1_frozen", "stage2_unfreeze"],
        unfreeze_vit_blocks: int = 2,
        unfreeze_freq_blocks: int = 1,
    ) -> None:
        """Set branch & fusion head trainability according to Stage 0 / 1 / 2 rules."""
        for param in self.head.parameters():
            param.requires_grad = True

        if stage == "standalone":
            for name, mod in self.branches.items():
                mod.set_trainable_mode("full")  # type: ignore[operator]
        elif stage == "stage1_frozen":
            for name, mod in self.branches.items():
                mod.set_trainable_mode("frozen")  # type: ignore[operator]
        elif stage == "stage2_unfreeze":
            for name, mod in self.branches.items():
                if name == "cnn":
                    mod.set_trainable_mode("top_only")  # type: ignore[operator]
                elif name == "vit":
                    mod.set_trainable_mode("top_only", unfreeze_last_blocks=unfreeze_vit_blocks)  # type: ignore[operator]
                elif name == "frequency":
                    mod.set_trainable_mode("top_only", unfreeze_top_blocks=unfreeze_freq_blocks)  # type: ignore[operator]
        else:
            raise ValueError(f"Unknown training stage: {stage}")
