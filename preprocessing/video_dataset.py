"""Dataset and manifest loaders for video clip training and fine-tuning."""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from preprocessing.image_preprocessing import DualStreamTransform
from preprocessing.video_preprocessing import ALLOWED_VIDEO_EXTENSIONS, extract_video_frames_from_path


@dataclass(frozen=True)
class VideoSample:
    """Single labeled video clip entry."""

    video_path: Path
    label: int  # 0 = REAL, 1 = AI-GENERATED
    split: str
    video_id: str
    generator_family: str = "unknown"


def _parse_label(raw: str | int) -> int:
    s = str(raw).strip().lower()
    if s in {"1", "ai", "fake", "ai-generated", "generated"}:
        return 1
    if s in {"0", "real", "authentic"}:
        return 0
    raise ValueError(f"Unrecognized video label: {raw!r}")


def load_video_manifest(manifest_csv: Path, data_root: Path | None = None) -> list[VideoSample]:
    """Load video clip entries from a CSV manifest."""
    root = data_root or manifest_csv.parent
    samples: list[VideoSample] = []
    with open(manifest_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            rel = row.get("rel_path") or row.get("video_path") or row.get("path")
            if not rel:
                raise ValueError(f"Manifest row {idx} missing rel_path/video_path column.")
            p = Path(rel)
            if not p.is_absolute():
                p = root / p
            samples.append(
                VideoSample(
                    video_path=p,
                    label=_parse_label(row["label"]),
                    split=str(row.get("split", "train")).strip().lower(),
                    video_id=str(row.get("video_id") or p.stem),
                    generator_family=str(row.get("generator_family") or "unknown"),
                )
            )
    return samples


def discover_video_samples(
    data_dir: Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> list[VideoSample]:
    """Discover videos under `<data_dir>/real` and `<data_dir>/fake` (or `ai`) with stratified splits."""
    real_dir = data_dir / "real"
    fake_candidates = [data_dir / "fake", data_dir / "ai", data_dir / "ai_generated"]
    fake_dir = next((d for d in fake_candidates if d.is_dir()), None)

    if not real_dir.is_dir() or fake_dir is None:
        raise FileNotFoundError(
            f"Expected '{data_dir / 'real'}' and '{data_dir / 'fake'}' (or 'ai') directories."
        )

    def _scan(folder: Path, label: int, family: str) -> list[VideoSample]:
        paths = sorted(
            p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in ALLOWED_VIDEO_EXTENSIONS
        )
        rng = random.Random(seed + label)
        rng.shuffle(paths)
        n_val = max(1, int(round(len(paths) * val_ratio))) if len(paths) >= 2 else 0
        out: list[VideoSample] = []
        for i, p in enumerate(paths):
            split = "val" if i < n_val else "train"
            out.append(
                VideoSample(
                    video_path=p,
                    label=label,
                    split=split,
                    video_id=f"{family}_{p.stem}_{i}",
                    generator_family=family,
                )
            )
        return out

    return _scan(real_dir, 0, "real_video") + _scan(fake_dir, 1, "ai_video")


class VideoClipDataset(Dataset):
    """Dataset returning `[T, 3, 224, 224]` spatial & frequency frame tensors per clip."""

    def __init__(
        self,
        samples: list[VideoSample],
        num_frames: int = 8,
        is_train: bool = True,
    ) -> None:
        self.samples = samples
        self.num_frames = max(1, int(num_frames))
        self.is_train = is_train
        self.transform = DualStreamTransform(is_train=is_train)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = self.samples[index]
        frames, _ = extract_video_frames_from_path(sample.video_path, num_frames=self.num_frames)
        # Pad short clips by repeating last frame so every tensor has exact length T
        while len(frames) < self.num_frames:
            frames.append(frames[-1])

        # Apply consistent horizontal flip across the entire clip during training
        flip = self.is_train and bool(torch.rand(1).item() < 0.5)
        sp_list: list[torch.Tensor] = []
        fq_list: list[torch.Tensor] = []

        orig_train = self.transform.is_train
        # Disable per-frame random hflip inside DualStreamTransform; handle clip-level flip here
        self.transform.is_train = False
        try:
            for sf in frames[: self.num_frames]:
                img = TF.hflip(sf.image) if flip else sf.image
                x_sp, x_fq = self.transform(img)
                sp_list.append(x_sp)
                fq_list.append(x_fq)
        finally:
            self.transform.is_train = orig_train

        return {
            "x_spatial": torch.stack(sp_list, dim=0),
            "x_freq": torch.stack(fq_list, dim=0),
            "label": torch.tensor(float(sample.label), dtype=torch.float32),
            "video_id": sample.video_id,
            "generator_family": sample.generator_family,
        }


def create_video_dataloader(
    samples: list[VideoSample],
    split: str,
    num_frames: int = 8,
    batch_size: int = 2,
    num_workers: int = 0,
    is_train: bool = True,
    seed: int = 42,
) -> DataLoader:
    """Build a DataLoader for a given split of VideoSample entries."""
    split_samples = [s for s in samples if s.split == split]
    if not split_samples:
        raise ValueError(f"No video samples found for split='{split}'.")
    ds = VideoClipDataset(split_samples, num_frames=num_frames, is_train=is_train)
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=gen if is_train else None,
    )
