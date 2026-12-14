"""Regression tests for GPU-server adaptation, runnable on CPU."""
import argparse
import hashlib

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from models.video_model import MediaTraceVideoModel
from preprocessing.dataset import verify_manifest_checksum
from preprocessing.image_preprocessing import DualStreamTransform
from preprocessing.video_preprocessing import _sample_indices
from training import adaptation as training


def test_mask_excludes_padding_from_attention_and_motion():
    model = MediaTraceVideoModel(active_branches=("frequency",)).eval()
    frames = torch.rand(1, 4, 3, 224, 224)
    mask = torch.tensor([[True, True, False, False]])
    with torch.no_grad():
        short = model(frames[:, :2], frames[:, :2])
        padded = model.forward_with_details(frames, frames, mask)
    torch.testing.assert_close(short, padded["logits"], atol=1e-5, rtol=1e-5)
    assert not padded["temporal_weights"][:, 2:].any()
    with pytest.raises(ValueError, match="valid frame"):
        model(frames, frames, ~torch.ones_like(mask))


def test_jitter_preserves_order_and_range():
    for count in [1, 4, 32]:
        idx = _sample_indices(11, count, True)
        assert sorted(set(idx)) == idx and len(idx) == min(11, count)
        assert 0 <= idx[0] <= idx[-1] < 11


def test_aligned_augmented_crop_keeps_native_scale():
    arr = np.repeat(np.arange(256, dtype=np.uint8)[:, None, None], 512, axis=1).repeat(3, axis=2)
    t = DualStreamTransform(is_train=True, align_crops=True)
    spatial, fq = t(Image.fromarray(arr))
    assert spatial.shape == fq.shape == (3, 224, 224)
    torch.testing.assert_close(fq[0, :, 0], spatial[0, :, 0] * 0.229 + 0.485)
    torch.testing.assert_close(torch.diff(fq[0, :, 0]), torch.full((223,), 1/255))


def test_guard_and_line_endings(tmp_path):
    guard = training.SplitGuard(verify=True)
    first, other = tmp_path / "data", tmp_path / "more"
    first.write_bytes(b"a\nb\n")
    other.write_bytes(b"abc")
    guard.check(first, "train", identity_id="person1")
    with pytest.raises(ValueError, match="leakage"):
        guard.check(other, "val", identity_id="person1")
    sidecar = tmp_path / "manifest.sha256"
    sidecar.write_text(hashlib.sha256(b"a\r\nb\r\n").hexdigest())
    verify_manifest_checksum(first, sidecar)
    with pytest.raises(ValueError, match="mismatch"):
        verify_manifest_checksum(other, sidecar)


def test_validation_fpr_cap_handles_ties():
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([1., 1., -2., 0., 2., 3.])
    threshold, _ = training.select_threshold([(y, scores)], 0.2)
    assert (training.sigmoid(scores[y == 0]) >= threshold).sum() == 0


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(1, 1)

    def configure_stage(self, name):
        pass

    def forward(self, x, fq):
        return self.fc(x)


def tiny_data():
    return [dict(x_spatial=torch.tensor([float(i)]), x_freq=torch.zeros(1),
                 label=float(i % 2), sample_weight=1.) for i in range(5)]


def test_partial_gradient_window_matches_full_batch():
    a, b = TinyModel(), TinyModel()
    b.load_state_dict(a.state_dict())
    for model, size, accum in [(a, 2, 4), (b, 5, 1)]:
        training.train_epoch(model, DataLoader(tiny_data(), batch_size=size),
                             torch.optim.SGD(model.parameters(), lr=0.1), torch.amp.GradScaler("cpu", enabled=False),
                             torch.device("cpu"), torch.float32, accum)
    torch.testing.assert_close(a.state_dict(), b.state_dict())


def test_interrupted_training_resumes_to_same_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    args = argparse.Namespace(batch_size=2, grad_accum=2, workers=0, require_cuda=False, precision="auto",
                              check_only=False, resume=False, seed=1, max_fpr=None,
                              init_ckpt=tmp_path/"init.pt", run_dir=tmp_path/"run",
                              out_ckpt=tmp_path/"model.pt", metrics_out=tmp_path/"report.json")
    model = TinyModel()
    torch.save(model.state_dict(), args.init_ckpt)
    ds = tiny_data()

    def run():
        training.adapt(args, model, ds, {"val": (ds, ds)}, [("stage1", 2, 0.01), ("stage2", 1, 0.005)], "abc")

    run()
    reference = torch.load(args.run_dir/"last.pt", weights_only=True)
    model.load_state_dict(torch.load(args.init_ckpt, weights_only=True))
    args.run_dir = tmp_path/"second"
    args.out_ckpt = tmp_path/"second.pt"
    orig = training.atomic_save

    def interrupt(payload, path):
        orig(payload, path)
        raise InterruptedError()

    monkeypatch.setattr(training, "atomic_save", interrupt)
    with pytest.raises(InterruptedError):
        run()
    monkeypatch.setattr(training, "atomic_save", orig)
    args.resume = True
    run()
    resumed = torch.load(args.run_dir/"last.pt", weights_only=True)
    torch.testing.assert_close(resumed["model"], reference["model"])
    assert resumed["history"] == reference["history"]
