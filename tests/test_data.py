"""Phase 2 tests for manifest integrity, dual-stream preprocessing, FFT math, and perturbations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from preprocessing.dataset import MediaTraceDataset, create_dataloader, load_manifest_rows
from preprocessing.fft_processing import FFTFeatureExtractor
from preprocessing.image_preprocessing import (
    DualStreamTransform,
    apply_center_crop_perturbation,
    apply_gaussian_noise,
    apply_jpeg_compression,
    apply_resize_perturbation,
)


ROOT = Path(__file__).resolve().parent.parent


def _load_spec() -> dict:
    return yaml.safe_load((ROOT / "configs" / "benchmark_spec.yaml").read_text(encoding="utf-8"))


def test_split_counts_and_disjoint_generators() -> None:
    spec = _load_spec()
    manifest_csv = ROOT / spec["manifest_csv"]
    sha_file = ROOT / spec["manifest_sha256"]

    train_rows = load_manifest_rows(manifest_csv, split="train", sha256_file=sha_file)
    val_rows = load_manifest_rows(manifest_csv, split="val", sha256_file=sha_file)
    seen_rows = load_manifest_rows(manifest_csv, split="test_seen", sha256_file=sha_file)
    unseen_rows = load_manifest_rows(manifest_csv, split="test_unseen", sha256_file=sha_file)

    assert len(train_rows) == 8156
    assert len(val_rows) == 1439
    assert len(seen_rows) == 2000
    assert len(unseen_rows) == 2000

    seen_gens = {r["generator_family"] for r in train_rows + val_rows + seen_rows}
    unseen_gens = {r["generator_family"] for r in unseen_rows}
    assert seen_gens.isdisjoint(unseen_gens)


def test_dual_stream_transform_native_and_small_reflect_pad() -> None:
    # 128x128 image simulating BigGAN should reflect-pad without failing
    small_arr = np.random.default_rng(7).integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
    small_img = Image.fromarray(small_arr, mode="RGB")

    t_eval = DualStreamTransform(is_train=False)
    sp, fq = t_eval(small_img)
    assert sp.shape == (3, 224, 224)
    assert fq.shape == (3, 224, 224)
    assert 0.0 <= float(fq.min()) and float(fq.max()) <= 1.0

    # Larger image (>=224) preserves center 224x224 pixels exactly in frequency stream
    large_arr = np.random.default_rng(11).integers(0, 255, size=(300, 300, 3), dtype=np.uint8)
    large_img = Image.fromarray(large_arr, mode="RGB")
    sp_l, fq_l = t_eval(large_img)
    assert sp_l.shape == (3, 224, 224)
    assert fq_l.shape == (3, 224, 224)
    expected_center = large_arr[38:262, 38:262, :].astype(np.float32) / 255.0
    np.testing.assert_allclose(fq_l.permute(1, 2, 0).numpy(), expected_center, atol=1e-6)


def test_fft_extractor_determinism_and_perturbation_sensitivity() -> None:
    extractor = FFTFeatureExtractor(patch_size=224, raps_bins=112)
    arr = np.random.default_rng(42).integers(0, 255, size=(256, 256, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")

    t_eval = DualStreamTransform(is_train=False)
    _, fq_clean = t_eval(img)
    _, fq_jpeg = t_eval(apply_jpeg_compression(img, quality=30))
    _, fq_noise = t_eval(apply_gaussian_noise(img, sigma=0.05, seed=99))
    _, fq_resize = t_eval(apply_resize_perturbation(img, scale=0.5, interpolation="bilinear"))
    _, fq_crop = t_eval(apply_center_crop_perturbation(img, fraction=0.75))

    spec1, raps1 = extractor(fq_clean.unsqueeze(0))
    spec2, raps2 = extractor(fq_clean.unsqueeze(0))
    assert spec1.shape == (1, 4, 224, 224)
    assert raps1.shape == (1, 112)
    assert torch.isfinite(spec1).all() and torch.isfinite(raps1).all()
    torch.testing.assert_close(spec1, spec2)
    torch.testing.assert_close(raps1, raps2)

    for pert_fq in [fq_jpeg, fq_noise, fq_resize, fq_crop]:
        spec_p, raps_p = extractor(pert_fq.unsqueeze(0))
        assert torch.isfinite(spec_p).all()
        assert float(torch.abs(raps1 - raps_p).mean()) > 1e-4


def test_perturbation_fn_is_picklable_for_windows_workers() -> None:
    import pickle
    from preprocessing.image_preprocessing import build_perturbation_fn

    for name, param in [("jpeg", 70), ("resize", 0.5), ("noise", 0.03), ("crop", 0.75)]:
        fn = build_perturbation_fn(name, param, interp="bicubic")
        restored = pickle.loads(pickle.dumps(fn))
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        out = restored(Image.fromarray(arr, mode="RGB"), 0)
        assert out.mode == "RGB"


def test_dataloader_loads_real_manifest_batch() -> None:
    spec = _load_spec()
    loader = create_dataloader(
        manifest_csv=ROOT / spec["manifest_csv"],
        data_root=ROOT / spec["data_root"],
        split="val",
        batch_size=4,
        num_workers=0,
        is_train=False,
        sha256_file=ROOT / spec["manifest_sha256"],
    )
    batch = next(iter(loader))
    assert batch["x_spatial"].shape == (4, 3, 224, 224)
    assert batch["x_freq"].shape == (4, 3, 224, 224)
    assert batch["label"].shape == (4,)
    assert len(batch["image_id"]) == 4
