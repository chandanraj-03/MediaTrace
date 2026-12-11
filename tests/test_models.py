"""Unit tests for CNN, ViT-Tiny, Frequency, and modular MediaTraceModel."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from models.fusion_model import MediaTraceModel


@pytest.mark.parametrize(
    "branches",
    [
        ("cnn",),
        ("vit",),
        ("frequency",),
        ("cnn", "vit"),
        ("cnn", "frequency"),
        ("vit", "frequency"),
        ("cnn", "vit", "frequency"),
    ],
)
def test_all_seven_branch_combinations_forward_backward(branches: tuple[str, ...]) -> None:
    model = MediaTraceModel(active_branches=branches, pretrained=False)
    x_sp = torch.randn(2, 3, 224, 224)
    x_fq = torch.rand(2, 3, 224, 224)
    out = model.forward_with_details(x_sp, x_fq)
    logits = out["logits"]
    assert logits.shape == (2, 1)
    assert torch.isfinite(logits).all()
    for name in branches:
        vec = out["branch_features"][name]
        assert vec.shape == (2, 256)
        norms = torch.norm(vec, p=2, dim=-1)
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-4, rtol=1e-4)

    loss = logits.mean()
    loss.backward()


def test_resnet_batchnorm_stays_frozen_during_train() -> None:
    model = MediaTraceModel(active_branches=("cnn",), pretrained=False, freeze_cnn_bn=True)
    model.configure_stage("standalone")
    model.train()
    cnn = model.branches["cnn"]
    for mod in cnn.backbone.modules():
        if isinstance(mod, nn.BatchNorm2d):
            assert not mod.training
            for p in mod.parameters():
                assert not p.requires_grad


def test_vit_attention_capture_returns_12_blocks() -> None:
    model = MediaTraceModel(active_branches=("vit",), pretrained=False)
    vit = model.branches["vit"]
    vit.eval()
    x_sp = torch.randn(2, 3, 224, 224)
    with vit.capture_attention_maps() as maps:
        _ = vit(x_sp)
    assert len(maps) == 12
    assert maps[0].shape[0] == 2
    assert maps[0].shape[2:] == (197, 197)


def test_stage0_to_stage1_and_stage2_trainability(tmp_path: Path) -> None:
    cnn_m = MediaTraceModel(active_branches=("cnn",), pretrained=False)
    vit_m = MediaTraceModel(active_branches=("vit",), pretrained=False)
    cnn_ckpt = tmp_path / "cnn.pt"
    vit_ckpt = tmp_path / "vit.pt"
    torch.save({"model_state_dict": cnn_m.state_dict()}, cnn_ckpt)
    torch.save({"model_state_dict": vit_m.state_dict()}, vit_ckpt)

    fused = MediaTraceModel(active_branches=("cnn", "vit"), pretrained=False)
    fused.load_stage0_branches({"cnn": cnn_ckpt, "vit": vit_ckpt})

    fused.configure_stage("stage1_frozen")
    assert all(not p.requires_grad for p in fused.branches.parameters())
    assert all(p.requires_grad for p in fused.head.parameters())

    fused.configure_stage("stage2_unfreeze", unfreeze_vit_blocks=2)
    assert any(p.requires_grad for p in fused.branches["cnn"].backbone.layer4.parameters())
    assert not any(p.requires_grad for p in fused.branches["cnn"].backbone.layer1.parameters())
    assert any(p.requires_grad for p in fused.branches["vit"].backbone.blocks[-1].parameters())
    assert not any(p.requires_grad for p in fused.branches["vit"].backbone.blocks[0].parameters())


def test_full_three_branch_stage1_and_stage2_freeze_cycle() -> None:
    model = MediaTraceModel(active_branches=("cnn", "vit", "frequency"), pretrained=False)
    model.configure_stage("stage1_frozen")
    model.train()
    assert not model.branches["frequency"].training
    assert all(not p.requires_grad for p in model.branches.parameters())
    model.configure_stage("stage2_unfreeze")
    assert any(p.requires_grad for p in model.branches["frequency"].parameters())
