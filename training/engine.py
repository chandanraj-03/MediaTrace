"""Shared FP16 training, gradient accumulation, TensorBoard, and latency engine."""

from __future__ import annotations

import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Count total and trainable parameters in a PyTorch module."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total, "trainable_params": trainable}


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
    measure_latency: bool = False,
) -> tuple[list[dict[str, Any]], float | None]:
    """Run deterministic inference over a DataLoader and optionally time ms/image."""
    model.eval()
    rows: list[dict[str, Any]] = []
    total_ms = 0.0
    total_imgs = 0

    for step_idx, batch in enumerate(loader):
        x_sp = batch["x_spatial"].to(device, non_blocking=True)
        x_fq = batch["x_freq"].to(device, non_blocking=True)
        labels = batch["label"].numpy()

        if measure_latency and device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.amp.autocast(device.type, enabled=use_amp and device.type == "cuda"):
            logits = model(x_sp, x_fq).squeeze(-1)

        if measure_latency and device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        # Skip step 0 warmup from latency averaging when multiple batches exist
        if measure_latency and (step_idx > 0 or len(loader) == 1):
            total_ms += dt_ms
            total_imgs += int(x_sp.shape[0])

        logits_np = logits.float().cpu().numpy()
        probs_np = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -50.0, 50.0)))
        for img_id, gen, lbl, lgt, prb in zip(
            batch["image_id"],
            batch["generator_family"],
            labels,
            logits_np,
            probs_np,
        ):
            rows.append({
                "image_id": str(img_id),
                "generator_family": str(gen),
                "label": int(lbl),
                "logit": float(lgt),
                "prob": float(prb),
            })

    latency = round(total_ms / max(total_imgs, 1), 3) if measure_latency else None
    return rows, latency


def save_predictions_csv(rows: list[dict[str, Any]], out_csv: Path) -> None:
    """Persist per-image prediction logits & probabilities for unified evaluation."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["image_id", "generator_family", "label", "logit", "prob"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    param_groups: list[dict[str, Any]],
    epochs: int,
    patience: int,
    grad_accum_steps: int,
    ckpt_path: Path,
    run_dir: Path,
    tb_dir: Path,
    device: torch.device,
    use_amp: bool = True,
    weight_decay: float = 1e-4,
    suspicious_acc_threshold: float = 0.99,
) -> dict[str, Any]:
    """Train with FP16 AMP, grad accumulation, cosine warmup, and val AUC early stopping."""
    model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, grad_accum_steps)))
    total_opt_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, int(0.10 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")

    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(tb_dir))

    best_val_auc = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    suspicious_triggered = False
    history: list[dict[str, Any]] = []
    peak_vram_mb = 0.0
    total_train_sec = 0.0

    for epoch in range(1, epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t_ep = time.perf_counter()

        model.train()
        running_loss = 0.0
        n_samples = 0
        optimizer.zero_grad(set_to_none=True)

        window_items = 0
        for step_idx, batch in enumerate(train_loader):
            x_sp = batch["x_spatial"].to(device, non_blocking=True)
            x_fq = batch["x_freq"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True).unsqueeze(1)

            with torch.amp.autocast(device.type, enabled=use_amp and device.type == "cuda"):
                logits = model(x_sp, x_fq)
                loss = criterion(logits, y)
                window_items += y.size(0)
                scaled_loss = loss * y.size(0) / grad_accum_steps

            scaler.scale(scaled_loss).backward()

            if (step_idx + 1) % grad_accum_steps == 0 or (step_idx + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                for param in model.parameters():
                    if param.grad is not None:
                        param.grad.mul_(grad_accum_steps / window_items)
                window_items = 0
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_norm=1.0,
                )
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() >= old_scale:
                    scheduler.step()

            bsz = int(y.shape[0])
            running_loss += float(loss.detach()) * bsz
            n_samples += bsz

        epoch_sec = time.perf_counter() - t_ep
        total_train_sec += epoch_sec
        ep_vram = (
            torch.cuda.max_memory_allocated(device) / (1024**2)
            if device.type == "cuda"
            else 0.0
        )
        peak_vram_mb = max(peak_vram_mb, ep_vram)
        train_loss = running_loss / max(n_samples, 1)

        val_rows, _ = predict_loader(model, val_loader, device=device, use_amp=use_amp)
        y_val = np.array([r["label"] for r in val_rows], dtype=np.int64)
        p_val = np.array([r["prob"] for r in val_rows], dtype=np.float64)
        val_auc = float(roc_auc_score(y_val, p_val))
        val_acc = float(accuracy_score(y_val, (p_val >= 0.5).astype(int)))

        if epoch <= 3 and val_acc >= suspicious_acc_threshold:
            suspicious_triggered = True
            print(
                f"WARNING: Epoch {epoch} val_acc={val_acc:.4f} >= {suspicious_acc_threshold} "
                "(possible shortcut/leakage check needed).",
                flush=True,
            )

        writer.add_scalar("train/loss", train_loss, epoch)
        writer.add_scalar("val/roc_auc", val_auc, epoch)
        writer.add_scalar("val/acc_0.5", val_acc, epoch)
        writer.add_scalar("hardware/peak_vram_mb", ep_vram, epoch)

        ep_rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_roc_auc": round(val_auc, 5),
            "val_acc_0.5": round(val_acc, 5),
            "epoch_sec": round(epoch_sec, 2),
            "peak_vram_mb": round(ep_vram, 1),
        }
        history.append(ep_rec)
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | loss={train_loss:.4f} | "
            f"val_auc={val_auc:.4f} | val_acc={val_acc:.4f} | "
            f"vram={ep_vram:.1f}MB | time={epoch_sec:.1f}s",
            flush=True,
        )

        if val_auc > best_val_auc + 1e-4:
            best_val_auc = val_auc
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "best_val_auc": best_val_auc,
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch} (best={best_epoch}).", flush=True)
                break

    writer.close()

    # Restore best checkpoint weights before returning
    best_payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_payload["model_state_dict"], strict=True)

    summary = {
        "best_epoch": best_epoch,
        "best_val_auc": round(best_val_auc, 5),
        "epochs_completed": len(history),
        "total_train_sec": round(total_train_sec, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "suspicious_accuracy_triggered": suspicious_triggered,
        "params": count_parameters(model),
        "history": history,
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
