"""Train or fine-tune MediaTraceVideoModel on real vs. AI-generated video clips."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn

from models.video_model import MediaTraceVideoModel
from preprocessing.video_dataset import create_video_dataloader, discover_video_samples, load_video_manifest
from training.engine import count_parameters, set_global_seed
from training.evaluate import compute_classification_metrics, fit_temperature, fit_youden_threshold, sigmoid


@torch.no_grad()
def evaluate_video_loader(
    model: MediaTraceVideoModel,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(logits, labels)` numpy arrays across a video DataLoader."""
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    for batch in loader:
        x_sp = batch["x_spatial"].to(device, non_blocking=True)
        x_fq = batch["x_freq"].to(device, non_blocking=True)
        labels = batch["label"].numpy()
        with torch.amp.autocast(device.type, enabled=use_amp and device.type == "cuda"):
            logits = model(x_sp, x_fq).squeeze(-1)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(labels.astype(np.int64))
    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)


def train_video_epoch(
    model: MediaTraceVideoModel,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    criterion: nn.Module,
    device: torch.device,
    grad_accum: int,
    use_amp: bool,
) -> float:
    """Run one FP16 gradient-accumulated training epoch over video clips."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_items = 0

    for step, batch in enumerate(loader):
        x_sp = batch["x_spatial"].to(device, non_blocking=True)
        x_fq = batch["x_freq"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True).unsqueeze(-1)

        with torch.amp.autocast(device.type, enabled=use_amp and device.type == "cuda"):
            logits = model(x_sp, x_fq)
            loss = criterion(logits, y) / grad_accum

        scaler.scale(loss).backward()
        if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=1.0,
            )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        bsz = int(x_sp.shape[0])
        total_loss += float(loss.detach().cpu()) * grad_accum * bsz
        total_items += bsz

    return total_loss / max(total_items, 1)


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
        help="Image Option C checkpoint used to initialize spatial/frequency branches.",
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
    args = parser.parse_args()

    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    if args.manifest_csv is not None:
        samples = load_video_manifest(args.manifest_csv, data_root=args.data_root)
    else:
        samples = discover_video_samples(args.data_dir, val_ratio=args.val_ratio, seed=args.seed)

    train_loader = create_video_dataloader(
        samples, "train", num_frames=args.num_frames, batch_size=args.batch_size, is_train=True, seed=args.seed
    )
    val_loader = create_video_dataloader(
        samples, "val", num_frames=args.num_frames, batch_size=args.batch_size, is_train=False, seed=args.seed
    )

    model = MediaTraceVideoModel(active_branches=("cnn", "vit", "frequency"), pretrained=False)
    if args.init_ckpt.is_file():
        model.load_image_checkpoint(args.init_ckpt)
        print(f"Initialized video backbone from {args.init_ckpt}")
    model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    best_auc = -1.0
    best_state = None

    stages = [
        ("head_only", args.epochs_stage1, args.lr_head),
        ("stage2_unfreeze", args.epochs_stage2, args.lr_backbone),
    ]
    for stage_name, n_epochs, lr in stages:
        if n_epochs <= 0:
            continue
        model.configure_stage(stage_name)  # type: ignore[arg-type]
        param_info = count_parameters(model)
        print(f"Stage {stage_name}: trainable={param_info['trainable_params']:,} / {param_info['total_params']:,}")

        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

        for epoch in range(1, n_epochs + 1):
            loss = train_video_epoch(
                model, train_loader, optimizer, scaler, criterion, device, args.grad_accum, use_amp
            )
            val_logits, val_labels = evaluate_video_loader(model, val_loader, device, use_amp=use_amp)
            val_probs = sigmoid(val_logits)
            metrics = compute_classification_metrics(val_labels, val_probs, threshold=0.5)
            auc = float(metrics["roc_auc"] or metrics["accuracy"])
            print(
                f"[{stage_name}][{epoch}/{n_epochs}] loss={loss:.4f} "
                f"val_acc={metrics['accuracy']:.4f} val_auc={metrics['roc_auc']}"
            )
            if auc >= best_auc:
                best_auc = auc
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    val_logits, val_labels = evaluate_video_loader(model, val_loader, device, use_amp=use_amp)
    val_probs = sigmoid(val_logits)
    val_threshold = fit_youden_threshold(val_labels, val_probs)
    temperature = fit_temperature(val_logits, val_labels)
    cal_probs = sigmoid(val_logits / temperature)
    final_metrics = {
        "val_threshold": round(val_threshold, 5),
        "temperature": round(temperature, 5),
        "val_raw": compute_classification_metrics(val_labels, val_probs, threshold=val_threshold),
        "val_calibrated": compute_classification_metrics(
            val_labels, cal_probs, threshold=float(sigmoid(np.array([np.log(val_threshold / (1 - val_threshold)) / temperature]))[0])
        ),
    }

    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "val_threshold": val_threshold,
            "temperature": temperature,
            "num_frames": args.num_frames,
            "active_branches": ["cnn", "vit", "frequency"],
        },
        args.out_ckpt,
    )
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(final_metrics, indent=2), encoding="utf-8")
    print(f"Saved video checkpoint to {args.out_ckpt} and metrics to {args.metrics_out}")


if __name__ == "__main__":
    main()
