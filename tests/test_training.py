"""Tests for calibration, thresholding, late-fusion, and training engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from models.fusion_model import MediaTraceModel
from training.engine import set_global_seed, train_model
from training.evaluate import compute_ece, evaluate_prediction_bundle, fit_temperature, fit_youden_threshold


class _TinySynthDataset(Dataset):
    def __init__(self, n: int = 12) -> None:
        self.n = n
        self.sp = torch.randn(n, 3, 224, 224)
        self.fq = torch.rand(n, 3, 224, 224)
        self.lbl = torch.tensor([i % 2 for i in range(n)], dtype=torch.float32)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict:
        return {
            "x_spatial": self.sp[idx],
            "x_freq": self.fq[idx],
            "label": self.lbl[idx],
            "image_id": f"id_{idx}",
            "generator_family": "ADM" if idx % 2 == 0 else "BigGAN",
            "split": "val",
        }


def test_calibration_and_threshold_metrics() -> None:
    rng = np.random.default_rng(42)
    y = np.array([0] * 100 + [1] * 100)
    logits = np.concatenate([rng.normal(-1.5, 0.8, 100), rng.normal(1.5, 0.8, 100)])
    probs = 1.0 / (1.0 + np.exp(-logits))

    thr = fit_youden_threshold(y, probs)
    assert 0.1 < thr < 0.9
    temp = fit_temperature(logits, y)
    assert 0.1 <= temp <= 10.0
    ece, bins = compute_ece(y, probs, n_bins=10)
    assert 0.0 <= ece <= 1.0 and len(bins) > 0

    rows = [
        {"image_id": f"i{i}", "generator_family": "ADM" if i < 100 else "BigGAN", "label": int(y[i]), "logit": float(logits[i]), "prob": float(probs[i])}
        for i in range(200)
    ]
    bundle = evaluate_prediction_bundle(rows, rows, rows, ge224_ids={f"i{i}" for i in range(0, 200, 2)}, n_boot=50)
    assert bundle["splits"]["test_seen"]["val_locked"]["roc_auc"] > 0.85
    assert "test_seen|ADM" in bundle["per_generator"]
    assert "ge224_only" in bundle["splits"]["test_seen"]


def test_train_engine_smoke(tmp_path: Path) -> None:
    set_global_seed(42)
    ds = _TinySynthDataset(12)
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    model = MediaTraceModel(active_branches=("frequency",), pretrained=False)
    model.configure_stage("standalone")
    summary = train_model(
        model=model,
        train_loader=loader,
        val_loader=loader,
        param_groups=[{"params": list(model.parameters()), "lr": 1e-3}],
        epochs=2,
        patience=2,
        grad_accum_steps=1,
        ckpt_path=tmp_path / "ckpt.pt",
        run_dir=tmp_path / "run",
        tb_dir=tmp_path / "tb",
        device=torch.device("cpu"),
        use_amp=False,
    )
    assert (tmp_path / "ckpt.pt").is_file()
    assert summary["epochs_completed"] == 2
