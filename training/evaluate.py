"""Evaluation metrics, calibration (ECE & Temperature Scaling), bootstrap CIs, and robustness."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from models.fusion_model import MediaTraceModel
from preprocessing.dataset import create_dataloader, load_manifest_rows
from training.engine import count_parameters, predict_loader


def sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))


def fit_youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select optimal decision threshold strictly on validation set via Youden's J."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    idx = int(np.argmax(j_scores))
    thr = float(thresholds[idx])
    if not np.isfinite(thr):
        return 0.5
    return float(np.clip(thr, 0.01, 0.99))


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on validation logits by minimizing NLL."""

    def nll(temp: float) -> float:
        p = np.clip(sigmoid(val_logits / temp), 1e-7, 1.0 - 1e-7)
        loss = -(val_labels * np.log(p) + (1.0 - val_labels) * np.log(1.0 - p))
        return float(np.mean(loss))

    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error (ECE) and reliability diagram bin statistics."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_info: list[dict[str, float]] = []
    n = len(y_true)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        conf = float(y_prob[mask].mean())
        acc = float(y_true[mask].mean())
        ece += (cnt / max(n, 1)) * abs(acc - conf)
        bins_info.append({"bin_mid": round(0.5 * (lo + hi), 3), "count": cnt, "conf": round(conf, 4), "acc": round(acc, 4)})
    return round(float(ece), 5), bins_info


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute standard forensic metrics, confusion matrix, Brier score, and ECE."""
    y_pred = (y_prob >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    ece, _ = compute_ece(y_true, y_prob, n_bins=n_bins)
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    return {
        "n": int(len(y_true)),
        "threshold": round(threshold, 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "roc_auc": round(auc, 5) if np.isfinite(auc) else None,
        "brier": round(float(brier_score_loss(y_true, y_prob)), 5),
        "ece": ece,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    n_boot: int = 500,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Stratified bootstrap confidence intervals for AUC, Accuracy, and F1."""
    rng = np.random.default_rng(seed)
    idx0 = np.where(y_true == 0)[0]
    idx1 = np.where(y_true == 1)[0]
    aucs, accs, f1s = [], [], []
    for _ in range(n_boot):
        s0 = rng.choice(idx0, size=len(idx0), replace=True)
        s1 = rng.choice(idx1, size=len(idx1), replace=True)
        idx = np.concatenate([s0, s1])
        yt = y_true[idx]
        yp = y_prob[idx]
        yhat = (yp >= threshold).astype(np.int64)
        aucs.append(roc_auc_score(yt, yp))
        accs.append(accuracy_score(yt, yhat))
        f1s.append(f1_score(yt, yhat, zero_division=0))

    alpha = (1.0 - ci) / 2.0
    lo_q, hi_q = alpha * 100.0, (1.0 - alpha) * 100.0
    return {
        "roc_auc_ci95": [round(float(np.percentile(aucs, lo_q)), 5), round(float(np.percentile(aucs, hi_q)), 5)],
        "accuracy_ci95": [round(float(np.percentile(accs, lo_q)), 5), round(float(np.percentile(accs, hi_q)), 5)],
        "f1_ci95": [round(float(np.percentile(f1s, lo_q)), 5), round(float(np.percentile(f1s, hi_q)), 5)],
    }


def load_preds_csv(csv_path: Path) -> list[dict[str, Any]]:
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["label"] = int(r["label"])
        r["logit"] = float(r["logit"])
        r["prob"] = float(r["prob"])
    return rows


def evaluate_prediction_bundle(
    val_rows: list[dict[str, Any]],
    test_seen_rows: list[dict[str, Any]],
    test_unseen_rows: list[dict[str, Any]],
    ge224_ids: set[str] | None = None,
    n_bins: int = 15,
    n_boot: int = 500,
) -> dict[str, Any]:
    """Evaluate val-calibrated thresholds, temperature scaling, per-generator & >=224 views."""
    y_val = np.array([r["label"] for r in val_rows], dtype=np.int64)
    l_val = np.array([r["logit"] for r in val_rows], dtype=np.float64)
    p_val = np.array([r["prob"] for r in val_rows], dtype=np.float64)

    tau = fit_youden_threshold(y_val, p_val)
    temp = fit_temperature(l_val, y_val)
    p_val_cal = sigmoid(l_val / temp)
    tau_cal = fit_youden_threshold(y_val, p_val_cal)

    out: dict[str, Any] = {
        "val_threshold": round(tau, 5),
        "temperature": round(temp, 5),
        "val_threshold_calibrated": round(tau_cal, 5),
        "splits": {},
        "per_generator": {},
    }

    for sp_name, sp_rows in [
        ("val", val_rows),
        ("test_seen", test_seen_rows),
        ("test_unseen", test_unseen_rows),
    ]:
        yt = np.array([r["label"] for r in sp_rows], dtype=np.int64)
        lt = np.array([r["logit"] for r in sp_rows], dtype=np.float64)
        pt = np.array([r["prob"] for r in sp_rows], dtype=np.float64)
        pt_cal = sigmoid(lt / temp)

        m_tau = compute_classification_metrics(yt, pt, threshold=tau, n_bins=n_bins)
        m_05 = compute_classification_metrics(yt, pt, threshold=0.5, n_bins=n_bins)
        ece_cal, _ = compute_ece(yt, pt_cal, n_bins=n_bins)
        brier_cal = round(float(brier_score_loss(yt, pt_cal)), 5)
        ci = bootstrap_ci(yt, pt, threshold=tau, n_boot=n_boot)

        sp_entry: dict[str, Any] = {
            "val_locked": m_tau,
            "fixed_0.5": m_05,
            "calibrated_ece": ece_cal,
            "calibrated_brier": brier_cal,
            "bootstrap": ci,
        }

        if ge224_ids is not None:
            sub = [r for r in sp_rows if r["image_id"] in ge224_ids]
            if sub:
                ys = np.array([r["label"] for r in sub], dtype=np.int64)
                ps = np.array([r["prob"] for r in sub], dtype=np.float64)
                sp_entry["ge224_only"] = compute_classification_metrics(ys, ps, threshold=tau, n_bins=n_bins)

        out["splits"][sp_name] = sp_entry

        if sp_name in {"test_seen", "test_unseen"}:
            by_gen: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in sp_rows:
                by_gen[r["generator_family"]].append(r)
            for gen, g_rows in sorted(by_gen.items()):
                yg = np.array([r["label"] for r in g_rows], dtype=np.int64)
                pg = np.array([r["prob"] for r in g_rows], dtype=np.float64)
                out["per_generator"][f"{sp_name}|{gen}"] = compute_classification_metrics(
                    yg, pg, threshold=tau, n_bins=n_bins
                )

    return out


def plot_reliability_comparison(
    eval_items: list[tuple[str, list[dict[str, Any]], float]],
    out_png: Path,
) -> None:
    """Plot reliability diagrams comparing experiments on test_seen / test_unseen."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6.5, 5.5))
    plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    for label, rows, temp in eval_items:
        yt = np.array([r["label"] for r in rows], dtype=np.int64)
        lt = np.array([r["logit"] for r in rows], dtype=np.float64)
        pt = sigmoid(lt / temp)
        ece, bins_info = compute_ece(yt, pt, n_bins=10)
        xs = [b["conf"] for b in bins_info]
        ys = [b["acc"] for b in bins_info]
        plt.plot(xs, ys, marker="o", label=f"{label} (ECE={ece:.3f})")
    plt.xlabel("Mean Predicted Confidence")
    plt.ylabel("Empirical Accuracy")
    plt.title("Reliability Diagram (Temperature-Scaled)")
    plt.legend(loc="best", fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()


def run_robustness_for_checkpoint(
    exp_name: str,
    active_branches: tuple[str, ...],
    ckpt_path: Path,
    val_threshold: float,
    spec: dict[str, Any],
    prep_cfg: dict[str, Any],
    device: torch.device,
    batch_size: int = 16,
    num_workers: int = 2,
) -> list[dict[str, Any]]:
    """Evaluate a trained checkpoint across all JPEG/Resize/Noise/Crop sweeps."""
    model = MediaTraceModel(active_branches=active_branches, pretrained=False)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    manifest_csv = ROOT / spec["manifest_csv"]
    sha_file = ROOT / spec["manifest_sha256"]
    data_root = ROOT / spec["data_root"]

    rob_cfg = prep_cfg["robustness_eval"]
    sweeps: list[tuple[str, float | int | None, str]] = [("clean", None, "bilinear")]
    for q in rob_cfg["jpeg_qualities"]:
        sweeps.append(("jpeg", int(q), "bilinear"))
    for sc in rob_cfg["resize_scales"]:
        for interp in rob_cfg["resize_interpolations"]:
            sweeps.append(("resize", float(sc), interp))
    for sig in rob_cfg["gaussian_noise_sigmas"]:
        sweeps.append(("noise", float(sig), "bilinear"))
    for frac in rob_cfg["center_crop_fractions"]:
        sweeps.append(("crop", float(frac), "bilinear"))

    results: list[dict[str, Any]] = []
    for split in ["test_seen", "test_unseen"]:
        for p_name, p_val, interp in sweeps:
            loader = create_dataloader(
                manifest_csv=manifest_csv,
                data_root=data_root,
                split=split,
                batch_size=batch_size,
                num_workers=num_workers,
                is_train=False,
                perturbation_name=None if p_name == "clean" else p_name,
                perturbation_param=p_val,
                perturbation_interp=interp,
                sha256_file=sha_file,
            )
            preds, _ = predict_loader(model, loader, device=device, use_amp=True)
            yt = np.array([r["label"] for r in preds], dtype=np.int64)
            yp = np.array([r["prob"] for r in preds], dtype=np.float64)
            m = compute_classification_metrics(yt, yp, threshold=val_threshold)
            results.append({
                "experiment": exp_name,
                "split": split,
                "perturbation": p_name,
                "param": "" if p_val is None else str(p_val),
                "interp": interp if p_name == "resize" else "",
                "accuracy": m["accuracy"],
                "f1": m["f1"],
                "roc_auc": m["roc_auc"],
                "ece": m["ece"],
            })
    return results


def aggregate_all_experiments(
    runs_root: Path,
    reports_root: Path,
    spec: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate all completed experiment/seed runs into summary CSVs and JSON."""
    manifest_csv = ROOT / spec["manifest_csv"]
    sha_file = ROOT / spec["manifest_sha256"]
    ge224_rows = load_manifest_rows(manifest_csv, min_dim=224, sha256_file=sha_file)
    ge224_ids = {r["image_id"] for r in ge224_rows}

    per_run_records: list[dict[str, Any]] = []
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_gen_grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    reliability_samples: list[tuple[str, list[dict[str, Any]], float]] = []

    for run_dir in sorted(runs_root.glob("*_seed*")):
        val_p = run_dir / "val_preds.csv"
        seen_p = run_dir / "test_seen_preds.csv"
        unseen_p = run_dir / "test_unseen_preds.csv"
        if not (val_p.is_file() and seen_p.is_file() and unseen_p.is_file()):
            continue

        exp_key, seed_part = run_dir.name.rsplit("_seed", 1)
        val_rows = load_preds_csv(val_p)
        seen_rows = load_preds_csv(seen_p)
        unseen_rows = load_preds_csv(unseen_p)

        eval_bundle = evaluate_prediction_bundle(
            val_rows,
            seen_rows,
            unseen_rows,
            ge224_ids=ge224_ids,
            n_bins=int(spec["evaluation"]["calibration_bins"]),
            n_boot=500,
        )

        train_meta = {}
        if (run_dir / "train_summary.json").is_file():
            train_meta = json.loads((run_dir / "train_summary.json").read_text(encoding="utf-8"))
        eval_meta = {}
        if (run_dir / "eval_meta.json").is_file():
            eval_meta = json.loads((run_dir / "eval_meta.json").read_text(encoding="utf-8"))

        eval_bundle["train_meta"] = train_meta
        eval_bundle["eval_meta"] = eval_meta
        (run_dir / "metrics.json").write_text(json.dumps(eval_bundle, indent=2), encoding="utf-8")

        seen_m = eval_bundle["splits"]["test_seen"]["val_locked"]
        unseen_m = eval_bundle["splits"]["test_unseen"]["val_locked"]
        seen_ge = eval_bundle["splits"]["test_seen"].get("ge224_only", {})
        unseen_ge = eval_bundle["splits"]["test_unseen"].get("ge224_only", {})

        rec = {
            "experiment": exp_key,
            "seed": int(seed_part),
            "val_threshold": eval_bundle["val_threshold"],
            "temperature": eval_bundle["temperature"],
            "seen_acc": seen_m["accuracy"],
            "seen_f1": seen_m["f1"],
            "seen_auc": seen_m["roc_auc"],
            "seen_ece": seen_m["ece"],
            "seen_ge224_auc": seen_ge.get("roc_auc"),
            "unseen_acc": unseen_m["accuracy"],
            "unseen_f1": unseen_m["f1"],
            "unseen_auc": unseen_m["roc_auc"],
            "unseen_ece": unseen_m["ece"],
            "unseen_ge224_auc": unseen_ge.get("roc_auc"),
            "params_total": train_meta.get("params", {}).get("total_params", eval_meta.get("total_params")),
            "params_trainable": train_meta.get("params", {}).get("trainable_params"),
            "peak_vram_mb": train_meta.get("peak_vram_mb"),
            "train_sec": train_meta.get("total_train_sec"),
            "inference_ms_per_img": eval_meta.get("inference_ms_per_img"),
        }
        per_run_records.append(rec)
        grouped[exp_key].append(rec)

        for gk, gm in eval_bundle["per_generator"].items():
            per_gen_grouped[(exp_key, gk)].append(gm)

        if int(seed_part) == 42 and exp_key in {"exp1_cnn", "exp2_vit", "exp3_frequency", "exp7_option_c_stage2", "exp0_mean_prob"}:
            reliability_samples.append((exp_key, unseen_rows, eval_bundle["temperature"]))

    # Mean +/- std summary across seeds
    summary_rows: list[dict[str, Any]] = []
    metric_cols = ["seen_acc", "seen_f1", "seen_auc", "seen_ece", "seen_ge224_auc", "unseen_acc", "unseen_f1", "unseen_auc", "unseen_ece", "unseen_ge224_auc", "peak_vram_mb", "train_sec", "inference_ms_per_img"]
    for exp_key, recs in sorted(grouped.items()):
        row: dict[str, Any] = {
            "experiment": exp_key,
            "n_seeds": len(recs),
            "params_total": recs[0]["params_total"],
            "params_trainable": recs[0]["params_trainable"],
        }
        for col in metric_cols:
            vals = [float(r[col]) for r in recs if r[col] is not None]
            if vals:
                row[f"{col}_mean"] = round(float(np.mean(vals)), 5)
                row[f"{col}_std"] = round(float(np.std(vals)), 5)
            else:
                row[f"{col}_mean"] = None
                row[f"{col}_std"] = None
        summary_rows.append(row)

    per_gen_summary: list[dict[str, Any]] = []
    for (exp_key, gen_key), gm_list in sorted(per_gen_grouped.items()):
        sp, gen = gen_key.split("|", 1)
        per_gen_summary.append({
            "experiment": exp_key,
            "split": sp,
            "generator": gen,
            "n_seeds": len(gm_list),
            "acc_mean": round(float(np.mean([g["accuracy"] for g in gm_list])), 5),
            "acc_std": round(float(np.std([g["accuracy"] for g in gm_list])), 5),
            "auc_mean": round(float(np.mean([g["roc_auc"] for g in gm_list])), 5),
            "auc_std": round(float(np.std([g["roc_auc"] for g in gm_list])), 5),
            "f1_mean": round(float(np.mean([g["f1"] for g in gm_list])), 5),
        })

    reports_root.mkdir(parents=True, exist_ok=True)
    if per_run_records:
        with open(reports_root / "per_run_results.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(per_run_records[0].keys()))
            w.writeheader()
            w.writerows(per_run_records)
    if summary_rows:
        with open(reports_root / "experiment_summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
    if per_gen_summary:
        with open(reports_root / "per_generator_summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(per_gen_summary[0].keys()))
            w.writeheader()
            w.writerows(per_gen_summary)
    if reliability_samples:
        plot_reliability_comparison(reliability_samples, reports_root / "reliability_unseen_seed42.png")

    bundle = {
        "experiments": summary_rows,
        "per_run_count": len(per_run_records),
    }
    (reports_root / "final_benchmark_summary.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return bundle


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate predictions and run optional robustness suite")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "benchmark_spec.yaml")
    parser.add_argument("--prep-config", type=Path, default=ROOT / "configs" / "preprocessing.yaml")
    parser.add_argument("--runs-root", type=Path, default=ROOT / "experiments" / "runs")
    parser.add_argument("--reports-root", type=Path, default=ROOT / "reports")
    parser.add_argument("--robustness", action="store_true", help="Run JPEG/Resize/Noise/Crop sweep on seed 42 checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    spec = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    prep_cfg = yaml.safe_load(args.prep_config.read_text(encoding="utf-8"))

    summary = aggregate_all_experiments(args.runs_root, args.reports_root, spec)
    print(json.dumps(summary, indent=2))

    if args.robustness:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        exp_targets = [
            ("exp1_cnn", ("cnn",), ROOT / "checkpoints" / f"exp1_cnn_seed{args.seed}.pt"),
            ("exp2_vit", ("vit",), ROOT / "checkpoints" / f"exp2_vit_seed{args.seed}.pt"),
            ("exp3_frequency", ("frequency",), ROOT / "checkpoints" / f"exp3_frequency_seed{args.seed}.pt"),
            ("exp4_cnn_vit_stage2", ("cnn", "vit"), ROOT / "checkpoints" / f"exp4_cnn_vit_stage2_seed{args.seed}.pt"),
            ("exp5_cnn_freq_stage2", ("cnn", "frequency"), ROOT / "checkpoints" / f"exp5_cnn_freq_stage2_seed{args.seed}.pt"),
            ("exp6_vit_freq_stage2", ("vit", "frequency"), ROOT / "checkpoints" / f"exp6_vit_freq_stage2_seed{args.seed}.pt"),
            ("exp7_option_c_stage1", ("cnn", "vit", "frequency"), ROOT / "checkpoints" / f"exp7_option_c_stage1_seed{args.seed}.pt"),
            ("exp7_option_c_stage2", ("cnn", "vit", "frequency"), ROOT / "checkpoints" / f"exp7_option_c_stage2_seed{args.seed}.pt"),
        ]
        all_rob: list[dict[str, Any]] = []
        for exp_name, branches, ckpt in exp_targets:
            metrics_p = args.runs_root / f"{exp_name}_seed{args.seed}" / "metrics.json"
            if not (ckpt.is_file() and metrics_p.is_file()):
                continue
            tau = float(json.loads(metrics_p.read_text(encoding="utf-8"))["val_threshold"])
            print(f"Running robustness sweep for {exp_name} (seed={args.seed}, tau={tau})...", flush=True)
            all_rob.extend(
                run_robustness_for_checkpoint(
                    exp_name=exp_name,
                    active_branches=branches,
                    ckpt_path=ckpt,
                    val_threshold=tau,
                    spec=spec,
                    prep_cfg=prep_cfg,
                    device=device,
                )
            )
        if all_rob:
            rob_csv = args.reports_root / "robustness_summary.csv"
            with open(rob_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(all_rob[0].keys()))
                w.writeheader()
                w.writerows(all_rob)
            (args.reports_root / "robustness_summary.json").write_text(json.dumps(all_rob, indent=2), encoding="utf-8")
            print(f"Robustness results saved to {rob_csv}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
