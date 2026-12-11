"""Train standalone branches: Exp 1 (CNN), Exp 2 (ViT-Tiny), and Exp 3 (Frequency)."""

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


EXP_TO_BRANCH = {
    "exp1_cnn": "cnn",
    "exp2_vit": "vit",
    "exp3_frequency": "frequency",
}


def run_single_branch(
    exp_name: str,
    seed: int,
    spec: dict[str, Any],
    br_cfg: dict[str, Any],
    exp_cfg: dict[str, Any],
    batch_size_override: int | None = None,
    epochs_override: int | None = None,
) -> dict[str, Any]:
    """Train and evaluate one standalone branch for a given seed."""
    set_global_seed(seed)
    branch = EXP_TO_BRANCH[exp_name]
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
        active_branches=(branch,),
        pretrained=True,
        proj_dim=int(br_cfg["branches"]["projection_dim"]),
        hidden_dim=int(br_cfg["fusion_head"]["hidden_dim"]),
        dropout=float(br_cfg["fusion_head"]["dropout"]),
        freeze_cnn_bn=freeze_bn,
        vit_drop_path=float(br_cfg["branches"]["vit"]["drop_path_rate"]),
        l2_normalize=bool(br_cfg["branches"]["l2_normalize_before_fusion"]),
    )
    model.configure_stage("standalone")

    branch_lr = float(br_cfg["branches"][branch]["lr"])
    branch_wd = float(br_cfg["branches"][branch]["weight_decay"])
    param_groups = [
        {"params": [p for p in model.branches.parameters() if p.requires_grad], "lr": branch_lr, "weight_decay": branch_wd},
        {"params": [p for p in model.head.parameters() if p.requires_grad], "lr": max(branch_lr, 3e-4), "weight_decay": 1e-4},
    ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = ROOT / "checkpoints" / f"{exp_name}_seed{seed}.pt"
    run_dir = ROOT / "experiments" / "runs" / f"{exp_name}_seed{seed}"
    tb_dir = ROOT / "experiments" / "tb" / f"{exp_name}_seed{seed}"

    e_cfg = exp_cfg["experiments"][exp_name]
    epochs = int(epochs_override or e_cfg["epochs"])
    patience = int(e_cfg["early_stopping_patience"])

    print(f"\n=== Training {exp_name} | seed={seed} | bs={phys_bs} (accum={grad_accum}) | freeze_bn={freeze_bn} ===", flush=True)
    summary = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        param_groups=param_groups,
        epochs=epochs,
        patience=patience,
        grad_accum_steps=grad_accum,
        ckpt_path=ckpt_path,
        run_dir=run_dir,
        tb_dir=tb_dir,
        device=device,
        use_amp=bool(hw["fp16_amp"]),
        weight_decay=branch_wd,
        suspicious_acc_threshold=float(spec["evaluation"]["suspicious_accuracy_halt"]),
    )

    val_rows, _ = predict_loader(model, val_loader, device=device, use_amp=bool(hw["fp16_amp"]))
    seen_rows, latency_ms = predict_loader(model, seen_loader, device=device, use_amp=bool(hw["fp16_amp"]), measure_latency=True)
    unseen_rows, _ = predict_loader(model, unseen_loader, device=device, use_amp=bool(hw["fp16_amp"]))

    save_predictions_csv(val_rows, run_dir / "val_preds.csv")
    save_predictions_csv(seen_rows, run_dir / "test_seen_preds.csv")
    save_predictions_csv(unseen_rows, run_dir / "test_unseen_preds.csv")

    eval_meta = {
        "experiment": exp_name,
        "seed": seed,
        "inference_ms_per_img": latency_ms,
        **count_parameters(model),
    }
    (run_dir / "eval_meta.json").write_text(json.dumps(eval_meta, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Train standalone branch experiments (Exp 1-3)")
    parser.add_argument("--exp", choices=["exp1_cnn", "exp2_vit", "exp3_frequency", "all"], default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    spec = yaml.safe_load((ROOT / "configs" / "benchmark_spec.yaml").read_text(encoding="utf-8"))
    br_cfg = yaml.safe_load((ROOT / "configs" / "branches.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text(encoding="utf-8"))

    seeds = args.seeds or [int(s) for s in spec["seeds"]]
    exps = ["exp1_cnn", "exp2_vit", "exp3_frequency"] if args.exp == "all" else [args.exp]

    for exp_name in exps:
        for seed in seeds:
            ckpt = ROOT / "checkpoints" / f"{exp_name}_seed{seed}.pt"
            preds = ROOT / "experiments" / "runs" / f"{exp_name}_seed{seed}" / "test_unseen_preds.csv"
            if args.skip_existing and ckpt.is_file() and preds.is_file():
                print(f"Skipping completed {exp_name} seed={seed}", flush=True)
                continue
            run_single_branch(
                exp_name, seed, spec, br_cfg, exp_cfg,
                batch_size_override=args.batch_size,
                epochs_override=args.epochs,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
