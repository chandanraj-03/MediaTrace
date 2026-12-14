"""Manifest-driven PyTorch Dataset and Windows-safe DataLoader factory."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any, Callable

import torch
from torch.utils.data import DataLoader, Dataset

from preprocessing.image_preprocessing import (
    DualStreamTransform,
    build_perturbation_fn,
    load_rgb_image_stripped,
)


def verify_manifest_checksum(manifest_csv: Path, sha256_file: Path | None = None) -> str:
    """Verify manifest integrity against its sidecar .sha256 file if provided."""
    actual = hashlib.sha256(manifest_csv.read_bytes()).hexdigest()
    if sha256_file is not None and sha256_file.is_file():
        expected = sha256_file.read_text(encoding="utf-8").strip().split()[0]
        if actual != expected:
            # Git checkout may translate the original Windows CSV to LF on Linux.
            lf = manifest_csv.read_bytes().replace(b"\r\n", b"\n")
            if any(hashlib.sha256(buf).hexdigest() == expected for buf in (lf, lf.replace(b"\n", b"\r\n"))):
                return actual
            raise ValueError(f"Manifest SHA-256 mismatch: expected {expected}, got {actual}")
    return actual


def load_manifest_rows(
    manifest_csv: Path,
    split: str | None = None,
    min_dim: int | None = None,
    generators: set[str] | None = None,
    sha256_file: Path | None = None,
) -> list[dict[str, Any]]:
    """Load rows from frozen CSV manifest with optional split/resolution/generator filtering."""
    verify_manifest_checksum(manifest_csv, sha256_file)
    with open(manifest_csv, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    filtered: list[dict[str, Any]] = []
    for row in rows:
        if split is not None and row["split"] != split:
            continue
        if generators is not None and row["generator_family"] not in generators:
            continue
        if min_dim is not None and min(int(row["width"]), int(row["height"])) < min_dim:
            continue
        filtered.append(row)
    return filtered


class MediaTraceDataset(Dataset):
    """Dataset resolving `rel_path` relative to `data_root` for Option B parity."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        data_root: Path,
        transform: DualStreamTransform,
        perturbation_fn: Callable[[Any, int], Any] | None = None,
    ) -> None:
        self.rows = rows
        self.data_root = Path(data_root)
        self.transform = transform
        self.perturbation_fn = perturbation_fn

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        img_path = self.data_root / row["rel_path"]
        img, _ = load_rgb_image_stripped(img_path)

        if self.perturbation_fn is not None:
            img = self.perturbation_fn(img, idx)

        x_spatial, x_freq = self.transform(img)
        return {
            "x_spatial": x_spatial,
            "x_freq": x_freq,
            "label": torch.tensor(float(row["label"]), dtype=torch.float32),
            "sample_weight": float(row.get("sample_weight", 1.0)),
            "image_id": row["image_id"],
            "generator_family": row["generator_family"],
            "split": row["split"],
        }


def create_dataloader(
    manifest_csv: Path,
    data_root: Path,
    split: str,
    batch_size: int = 8,
    num_workers: int = 2,
    is_train: bool = False,
    seed: int = 42,
    min_dim: int | None = None,
    perturbation_name: str | None = None,
    perturbation_param: float | int | None = None,
    perturbation_interp: str = "bilinear",
    sha256_file: Path | None = None,
    persistent_workers: bool = True,
    pin_memory: bool = True,
) -> DataLoader:
    """Create a reproducible, Windows-safe PyTorch DataLoader for a split."""
    rows = load_manifest_rows(
        manifest_csv=manifest_csv,
        split=split,
        min_dim=min_dim,
        sha256_file=sha256_file,
    )
    transform = DualStreamTransform(is_train=is_train)
    pert_fn = build_perturbation_fn(perturbation_name, perturbation_param, interp=perturbation_interp)
    dataset = MediaTraceDataset(
        rows=rows,
        data_root=data_root,
        transform=transform,
        perturbation_fn=pert_fn,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        persistent_workers=persistent_workers and num_workers > 0,
        generator=generator if is_train else None,
        drop_last=False,
    )
