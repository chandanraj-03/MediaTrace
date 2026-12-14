"""Train or fine-tune MediaTraceVideoModel on real vs. AI-generated video clips."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from models.video_model import MediaTraceVideoModel
from preprocessing.video_dataset import VideoClipDataset, discover_video_samples, load_video_manifest
from training.engine import set_global_seed
from training.adaptation import SplitGuard, adapt, add_options, digest


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune MediaTraceVideoModel on video clips.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--data-dir", type=Path, help="Folder containing real/ and fake/ (or ai/) video subfolders.")
    src.add_argument("--manifest-csv", type=Path, help="CSV manifest with rel_path, label, split columns.")
    parser.add_argument("--data-root", type=Path, default=None, help="Base folder for relative paths in --manifest-csv.")
    parser.add_argument(
        "--init-ckpt",
        type=Path,
        default=ROOT / "checkpoints" / "exp7_option_c_stage2_seed42.pt",
        help="Image checkpoint used to initialize spatial/frequency branches.",
    )
    parser.add_argument("--out-ckpt", type=Path, default=ROOT / "checkpoints" / "mediatrace_video.pt")
    parser.add_argument("--metrics-out", type=Path, default=ROOT / "reports" / "video_metrics.json")
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--epochs-stage1", type=int, default=6)
    parser.add_argument("--epochs-stage2", type=int, default=6)
    parser.add_argument("--lr-head", type=float, default=3e-4)
    parser.add_argument("--lr-backbone", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "experiments/runs/video_adapted")
    add_options(parser)
    args = parser.parse_args()
    if not 1 <= args.num_frames <= 32:
        parser.error("--num-frames must be between 1 and 32")
    set_global_seed(args.seed)
    if args.manifest_csv is not None:
        samples = load_video_manifest(args.manifest_csv, data_root=args.data_root)
        fingerprint = digest(args.manifest_csv)
    else:
        samples = discover_video_samples(args.data_dir, val_ratio=args.val_ratio, seed=args.seed)
        fingerprint = hashlib.sha256(repr(samples).encode()).hexdigest()
        print("Folder split cannot enforce identity or source separation. Prefer a grouped manifest.")
    guard = SplitGuard(args.verify_files)
    for sample in samples:
        path = sample.video_path.resolve(strict=True)
        guard.check(path, sample.split, sample.sha256, group_id=sample.group_id,
                    identity_id=sample.identity_id, video_id=sample.video_id, source_id=sample.source_id)
    for split in ("train", "val"):
        if {s.label for s in samples if s.split == split} != {0, 1}:
            parser.error(f"{split} must contain both REAL and AI-generated clips")
    train = VideoClipDataset([s for s in samples if s.split == "train"], args.num_frames, True)
    evaluations = {}
    for split in sorted({s.split for s in samples} - {"train"}):
        subset = [s for s in samples if s.split == split]
        evaluations[split] = tuple(VideoClipDataset(subset, args.num_frames, False, stress=v) for v in (False, True))
    model = MediaTraceVideoModel(pretrained=False)
    model.backbone.use_gradient_checkpointing = args.checkpointing
    model.load_image_checkpoint(args.init_ckpt)
    stages = [("head_only", args.epochs_stage1, args.lr_head), ("stage2_unfreeze", args.epochs_stage2, args.lr_backbone)]
    adapt(args, model, train, evaluations, stages, fingerprint)


if __name__ == "__main__":
    main()
