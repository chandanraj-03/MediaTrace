"""Two-stage fusion trainer for Exp 4 (CNN+ViT), Exp 5 (CNN+Freq), Exp 6 (ViT+Freq), Exp 7 (Option C)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import yaml

from models.fusion_model import MediaTraceModel
from preprocessing.dataset import create_dataloader
from training.engine import count_parameters, predict_loader, save_predictions_csv, set_global_seed, train_model


STAGE0_CKPT_NAMES = {
    "cnn": "exp1_cnn",
    "vit": "exp2_vit",
    "frequency": "exp3_frequency",
}

FUSION_EXPS = {
    "exp4_cnn_vit": ("cnn", "vit"),
    "exp5_cnn_freq": ("cnn", "frequency"),
    "exp6_vit_freq": ("vit", "frequency"),
    "exp7_option_c": ("cnn", "vit", "frequency"),
}


def _evaluate_and_save(
    model: MediaTraceModel,
    exp_stage_key: str,
    seed: int,
    val_loader: Any,
    seen_loader: Any,
    unseen_loader: Any,
    device: torch.device,
    use_amp: bool,
) -> None:
    run_dir = ROOT / "experiments" / "runs" / f"{exp_stage_key}_seed{seed}"
    val_rows, _ = predict_loader(model, val_loader, device=device, use_amp=use_amp)
    seen_rows, latency_ms = predict_loader(model, seen_loader, device=device, use_amp=use_amp, measure_latency=True)
    unseen_rows, _ = predict_loader(model, unseen_loader, device=device, use_amp=use_amp)

    save_predictions_csv(val_rows, run_dir / "val_preds.csv")
    save_predictions_csv(seen_rows, run_dir / "test_seen_preds.csv")
    save_predictions_csv(unseen_rows, run_dir / "test_unseen_preds.csv")

    (run_dir / "eval_meta.json").write_text(
        json.dumps(
            {
                "experiment": exp_stage_key,
                "seed": seed,
                "inference_ms_per_img": latency_ms,
                **count_parameters(model),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def run_fusion_experiment(
    exp_name: str,
    seed: int,
    spec: dict[str, Any],
    br_cfg: dict[str, Any],
    exp_cfg: dict[str, Any],
    batch_size_override: int | None = None,
    stage1_epochs_override: int | None = None,
    stage2_epochs_override: int | None = None,
) -> None:
    """Execute Stage 1 (frozen branches) and Stage 2 (controlled unfreeze) for one seed."""
    set_global_seed(seed)
    active_branches = FUSION_EXPS[exp_name]
    hw = br_cfg["hardware"]
    phys_bs = int(batch_size_override or hw["physical_batch_size"])
    eff_bs = int(hw["effective_batch_size"])
    grad_accum = max(1, eff_bs // phys_bs)
    num_workers = int(hw["num_workers"])

    manifest_csv = ROOT / spec["manifest_csv"]
    sha_file = ROOT / spec["manifest_sha256"]
    data_root = ROOT / spec["data_root"]

    train_loader = create_dataloader(
        manifest_csv, data_root, "train",
        batch_size=phys_bs, num_workers=num_workers, is_train=True, seed=seed, sha256_file=sha_file,
    )
    val_loader = create_dataloader(
        manifest_csv, data_root, "val",
        batch_size=phys_bs, num_workers=num_workers, is_train=False, seed=seed, sha256_file=sha_file,
    )
    seen_loader = create_dataloader(
        manifest_csv, data_root, "test_seen",
        batch_size=phys_bs, num_workers=num_workers, is_train=False, seed=seed, sha256_file=sha_file,
    )
    unseen_loader = create_dataloader(
        manifest_csv, data_root, "test_unseen",
        batch_size=phys_bs, num_workers=num_workers, is_train=False, seed=seed, sha256_file=sha_file,
    )

    freeze_bn = phys_bs < int(br_cfg["branches"]["cnn"]["freeze_bn_below_batch"])
    model = MediaTraceModel(
        active_branches=active_branches,
        pretrained=False,
        proj_dim=int(br_cfg["branches"]["projection_dim"]),
        hidden_dim=int(br_cfg["fusion_head"]["hidden_dim"]),
        dropout=float(br_cfg["fusion_head"]["dropout"]),
        freeze_cnn_bn=freeze_bn,
        vit_drop_path=float(br_cfg["branches"]["vit"]["drop_path_rate"]),
        l2_normalize=bool(br_cfg["branches"]["l2_normalize_before_fusion"]),
    )

    stage0_ckpts = {
        b: ROOT / "checkpoints" / f"{STAGE0_CKPT_NAMES[b]}_seed{seed}.pt"
        for b in active_branches
    }
    model.load_stage0_branches(stage0_ckpts)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    e_cfg = exp_cfg["experiments"][exp_name]
    proto = exp_cfg["fusion_protocol"]

    # ---------------- Stage 1: Frozen Backbones ----------------
    model.configure_stage("stage1_frozen")
    s1_key = f"{exp_name}_stage1"
    s1_epochs = int(stage1_epochs_override or e_cfg["stage1_frozen_epochs"])
    s1_ckpt = ROOT / "checkpoints" / f"{s1_key}_seed{seed}.pt"
    s1_run = ROOT / "experiments" / "runs" / f"{s1_key}_seed{seed}"
    s1_tb = ROOT / "experiments" / "tb" / f"{s1_key}_seed{seed}"

    print(f"\n=== {s1_key} (Frozen Backbones) | seed={seed} | bs={phys_bs} ===", flush=True)
    train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        param_groups=[{"params": [p for p in model.head.parameters() if p.requires_grad], "lr": float(proto["stage1"]["head_lr"])}],
        epochs=s1_epochs,
        patience=int(proto["stage1"]["early_stopping_patience"]),
        grad_accum_steps=grad_accum,
        ckpt_path=s1_ckpt,
        run_dir=s1_run,
        tb_dir=s1_tb,
        device=device,
        use_amp=bool(hw["fp16_amp"]),
        weight_decay=1e-4,
        suspicious_acc_threshold=float(spec["evaluation"]["suspicious_accuracy_halt"]),
    )
    _evaluate_and_save(model, s1_key, seed, val_loader, seen_loader, unseen_loader, device, bool(hw["fp16_amp"]))

    # ---------------- Stage 2: Controlled Joint Unfreeze ----------------
    model.configure_stage(
        "stage2_unfreeze",
        unfreeze_vit_blocks=int(proto["stage2"]["unfreeze_vit_last_blocks"]),
        unfreeze_freq_blocks=int(proto["stage2"]["unfreeze_freq_top_blocks"]),
    )
    s2_key = f"{exp_name}_stage2"
    s2_epochs = int(stage2_epochs_override or e_cfg["stage2_unfreeze_epochs"])
    s2_ckpt = ROOT / "checkpoints" / f"{s2_key}_seed{seed}.pt"
    s2_run = ROOT / "experiments" / "runs" / f"{s2_key}_seed{seed}"
    s2_tb = ROOT / "experiments" / "tb" / f"{s2_key}_seed{seed}"

    head_lr = float(proto["stage2"]["head_lr"])
    bb_mult = float(proto["stage2"]["backbone_lr_multiplier"])
    param_groups = [
        {
            "params": [p for p in model.branches.parameters() if p.requires_grad],
            "lr": head_lr * bb_mult,
            "weight_decay": 1e-4,
        },
        {
            "params": [p for p in model.head.parameters() if p.requires_grad],
            "lr": head_lr,
            "weight_decay": 1e-4,
        },
    ]

    print(f"\n=== {s2_key} (Controlled Unfreeze) | seed={seed} | bs={phys_bs} ===", flush=True)
    train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        param_groups=param_groups,
        epochs=s2_epochs,
        patience=int(proto["stage2"]["early_stopping_patience"]),
        grad_accum_steps=grad_accum,
        ckpt_path=s2_ckpt,
        run_dir=s2_run,
        tb_dir=s2_tb,
        device=device,
        use_amp=bool(hw["fp16_amp"]),
        weight_decay=1e-4,
        suspicious_acc_threshold=float(spec["evaluation"]["suspicious_accuracy_halt"]),
    )
    _evaluate_and_save(model, s2_key, seed, val_loader, seen_loader, unseen_loader, device, bool(hw["fp16_amp"]))


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Stage 1 & 2 fusion experiments (Exp 4-7)")
    parser.add_argument("--exp", choices=[*FUSION_EXPS.keys(), "all"], default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--stage1-epochs", type=int, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    spec = yaml.safe_load((ROOT / "configs" / "benchmark_spec.yaml").read_text(encoding="utf-8"))
    br_cfg = yaml.safe_load((ROOT / "configs" / "branches.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text(encoding="utf-8"))

    seeds = args.seeds or [int(s) for s in spec["seeds"]]
    exps = list(FUSION_EXPS.keys()) if args.exp == "all" else [args.exp]

    for exp_name in exps:
        for seed in seeds:
            ckpt = ROOT / "checkpoints" / f"{exp_name}_stage2_seed{seed}.pt"
            preds = ROOT / "experiments" / "runs" / f"{exp_name}_stage2_seed{seed}" / "test_unseen_preds.csv"
            if args.skip_existing and ckpt.is_file() and preds.is_file():
                print(f"Skipping completed {exp_name} seed={seed}", flush=True)
                continue
            run_fusion_experiment(
                exp_name, seed, spec, br_cfg, exp_cfg,
                batch_size_override=args.batch_size,
                stage1_epochs_override=args.stage1_epochs,
                stage2_epochs_override=args.stage2_epochs,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
