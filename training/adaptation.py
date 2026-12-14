"""Shared single-GPU trainer for image adaptation and temporal fine-tuning."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F
from torch.utils.data import DataLoader

from training.evaluate import compute_classification_metrics, fit_temperature, fit_youden_threshold, sigmoid


def add_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    parser.add_argument("--resume", action="store_true", help="Resume the last completed epoch from --run-dir")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Validate data and test one forward pass per evaluation set")
    parser.add_argument("--verify-files", action="store_true", help="Hash all media and verify any supplied SHA-256")
    parser.add_argument("--max-fpr", type=float, help="Constrain empirical validation false positive rate per domain")
    parser.add_argument("--checkpointing", action="store_true", help="Recompute branch activations to reduce GPU memory")


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class SplitGuard:
    """Reject duplicates and shared subject/source groups across partitions."""
    def __init__(self, verify=False):
        self.verify = verify
        self.files = set()
        self.hashes = set()
        self.groups = {}

    def check(self, path, split, sha="", **groups):
        if split not in {"train", "val", "test"} and not split.startswith("test_"):
            raise ValueError(f"Unexpected split {split!r} for {path}")
        if path in self.files:
            raise ValueError(f"Duplicate file: {path}")
        self.files.add(path)
        if self.verify:
            actual = digest(path)
            if sha and actual != sha.lower():
                raise ValueError(f"SHA-256 mismatch: {path}")
            sha = actual
        if sha:
            if sha.lower() in self.hashes:
                raise ValueError(f"Duplicate content hash for {path}")
            self.hashes.add(sha.lower())
        for key, group in groups.items():
            if group and self.groups.setdefault((key, group), split) != split:
                raise ValueError(f"Cross-split leakage in {key}={group}: {path}")


def atomic_save(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def select_threshold(domains, max_fpr):
    """Use clean validation only. Ties at a quantile must not exceed the cap."""
    y, logits = (np.concatenate(items) for items in zip(*domains))
    threshold = fit_youden_threshold(y, sigmoid(logits))
    if max_fpr is not None:
        if not 0 <= max_fpr < 1:
            raise ValueError("--max-fpr must be in [0, 1)")
        for labels, scores in domains:
            real = np.sort(sigmoid(scores[labels == 0]))[::-1]
            boundary = real[math.floor(max_fpr * len(real))]
            threshold = max(threshold, float(np.nextafter(boundary, 1.0)))
        if threshold >= 1:
            raise ValueError("Saturated validation scores prevent this FPR constraint.")
    return threshold, fit_temperature(logits, y)


def metrics(labels, logits, threshold, temperature):
    scores = sigmoid(logits)
    result = compute_classification_metrics(labels, scores, threshold)
    result["threshold"] = threshold
    negatives = result["tn"] + result["fp"]
    result["false_positive_rate"] = result["fp"] / negatives if negatives else None
    calibrated = sigmoid(logits / temperature)
    scaled = compute_classification_metrics(labels, calibrated, 0.5)
    result.update(calibrated_ece=scaled["ece"], calibrated_brier=scaled["brier"])
    return result


def _forward(model, batch, device):
    args = [batch[k].to(device, non_blocking=True) for k in ("x_spatial", "x_freq")]
    if "frame_mask" in batch:
        args.append(batch["frame_mask"].to(device, non_blocking=True))
    return model(*args).flatten().float()


@torch.inference_mode()
def predict(model, loader, device, check_only=False):
    model.eval()
    scores, labels = [], []
    for batch in loader:
        scores.append(_forward(model, batch, device).cpu())
        labels.append(batch["label"])
        if check_only:
            break
    logits = torch.cat(scores).double().numpy()
    if not np.isfinite(logits).all():
        raise FloatingPointError("Non-finite evaluation logits")
    return torch.cat(labels).long().numpy(), logits


def train_epoch(model, loader, optimizer, scaler, device, dtype, accumulation):
    model.train()
    if hasattr(model, "backbone") and not any(p.requires_grad for p in model.backbone.parameters()):
        model.backbone.eval()
    optimizer.zero_grad(set_to_none=True)
    loss_sum, count, window, updates = 0., 0, 0, 0
    for step, batch in enumerate(loader, 1):
        labels = batch["label"].to(device, non_blocking=True).float()
        with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
            logits = _forward(model, batch, device)
            losses = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
            weights = batch["sample_weight"].to(device, non_blocking=True).float()
            loss = (losses * weights).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at batch {step}. Retry with --precision fp32.")
        n = len(labels)
        count += n
        window += n
        loss_sum += loss.detach().item() * n
        nominal = loader.batch_size * accumulation
        scaler.scale(loss * (n / nominal)).backward()
        if step % accumulation == 0 or step == len(loader):
            scaler.unscale_(optimizer)
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.mul_(nominal / window)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not scaler.is_enabled())
            previous = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            updates += int(scaler.get_scale() >= previous)
            optimizer.zero_grad(set_to_none=True)
            window = 0
    if not updates:
        raise FloatingPointError("All optimizer updates skipped. Retry with --precision fp32.")
    return loss_sum / count


def adapt(args, model, train_ds, evaluations, stages, fingerprint):
    """Each evaluation domain maps to (clean, stress) datasets. Tests run only after selection."""
    if min(args.batch_size, args.grad_accum) < 1 or args.workers < 0:
        raise ValueError("Invalid batch size, accumulation or worker count")
    if any(epochs < 0 or lr <= 0 for _, epochs, lr in stages) or not any(n for _, n, _ in stages):
        raise ValueError("Use positive learning rates and at least one training epoch")
    if args.max_fpr is not None and not 0 <= args.max_fpr < 1:
        raise ValueError("--max-fpr must be in [0, 1)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA requested but unavailable")
    precision = args.precision
    if precision == "auto":
        precision = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if device.type == "cuda" else "fp32"
    if precision != "fp32" and (device.type != "cuda" or (precision == "bf16" and not torch.cuda.is_bf16_supported())):
        raise ValueError(f"Unsupported precision {precision} on this device")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
    model.to(device)
    print(f"device={device} precision={precision} train={len(train_ds)} effective_batch={args.grad_accum * args.batch_size}", flush=True)

    def loader(ds, train=False):
        return DataLoader(ds, batch_size=args.batch_size, shuffle=train, num_workers=args.workers,
                          pin_memory=device.type == "cuda", prefetch_factor=2 if args.workers else None)

    validation = {k: v for k, v in evaluations.items() if k.startswith("val")}
    if args.check_only:
        for name, ds in [("train", train_ds)] + [(k, ds) for k, pair in evaluations.items() for ds in pair]:
            y, _ = predict(model, loader(ds), device, check_only=True)
            print(f"{name}: checked {len(y)} of {len(ds)}")
        return
    run = args.run_dir
    last = run / "last.pt"
    if len({p.resolve() for p in (last, args.init_ckpt, args.out_ckpt, args.metrics_out)}) != 4:
        raise ValueError("Input checkpoint, recovery file, output checkpoint and metrics need distinct paths")
    if args.out_ckpt.exists():
        raise FileExistsError(f"Choose an unused output checkpoint: {args.out_ckpt}")
    if last.exists() and not args.resume:
        raise FileExistsError(f"Use --resume or choose a new run directory: {run}")
    signature = {k: str(v) for k, v in vars(args).items()
                 if k not in {"resume", "require_cuda", "check_only", "out_ckpt", "metrics_out", "run_dir"}}
    signature.update(data_sha256=fingerprint, init_sha256=digest(args.init_ckpt), resolved_precision=precision)
    best, best_score, history, completed = None, -1., [], 0
    resume = None
    if args.resume:
        resume = torch.load(last, map_location="cpu", weights_only=True)
        if signature != resume["signature"]:
            raise ValueError("Resume settings or data differ from the saved run.")
        model.load_state_dict(resume["model"])
        best, best_score = resume["best"], resume["best_score"]
        history, completed = resume["history"], resume["completed"]
    index = 0
    for stage, epochs, lr in stages:
        if index + epochs <= completed:
            index += epochs
            continue
        if index == completed and best is not None:
            model.load_state_dict(best)
        model.configure_stage(stage)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
        if resume is not None and index < completed:
            optimizer.load_state_dict(resume["optimizer"])
            scaler.load_state_dict(resume["scaler"])
        resume = None
        for epoch in range(1, epochs + 1):
            index += 1
            if index <= completed:
                continue
            seed = args.seed + index
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            loss = train_epoch(model, loader(train_ds, True), optimizer, scaler, device, dtype, args.grad_accum)
            aucs = {}
            for key, pair in validation.items():
                for view, ds in zip(("clean", "stress"), pair):
                    labels, logits = predict(model, loader(ds), device)
                    aucs[f"{key}_{view}"] = float(roc_auc_score(labels, logits))
            score = float(np.mean(list(aucs.values())))
            if score > best_score:
                best_score = score
                best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            row = dict(stage=stage, epoch=epoch, loss=loss, mean_auc=score, aucs=aucs)
            history.append(row)
            print(json.dumps(row), flush=True)
            atomic_save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                             best=best, best_score=best_score, history=history, completed=index, signature=signature), last)
    model.load_state_dict(best)
    clean = {k: predict(model, loader(pair[0]), device) for k, pair in validation.items()}
    threshold, temp = select_threshold(list(clean.values()), args.max_fpr)
    report = dict(val_threshold=threshold, temperature=temp, best_mean_auc=best_score, history=history,
                  signature=signature, splits={})
    for key, pair in evaluations.items():
        for view, ds in zip(("clean", "stress"), pair):
            y, logits = clean[key] if key in clean and view == "clean" else predict(model, loader(ds), device)
            report["splits"][f"{key}_{view}"] = metrics(y, logits, threshold, temp)
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    atomic_save(dict(model_state_dict=best, val_threshold=threshold, temperature=temp,
                     active_branches=["cnn", "vit", "frequency"], num_frames=getattr(args, "num_frames", None),
                     training_profile="robust_v2", data_sha256=fingerprint), args.out_ckpt)
    print(f"Saved {args.out_ckpt} and {args.metrics_out}", flush=True)
