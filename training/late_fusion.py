"""Exp 0: Late-fusion baseline (mean_logit, mean_prob, val-fitted logistic stacking)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression

from training.engine import save_predictions_csv
from training.evaluate import load_preds_csv, sigmoid


def _align_split_predictions(
    runs_root: Path,
    sources: list[str],
    seed: int,
    split_file: str,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    """Load and align prediction CSVs across source branches by image_id."""
    per_src = []
    for src in sources:
        rows = load_preds_csv(runs_root / f"{src}_seed{seed}" / split_file)
        rows.sort(key=lambda r: r["image_id"])
        per_src.append(rows)

    base = per_src[0]
    for other in per_src[1:]:
        assert [r["image_id"] for r in base] == [r["image_id"] for r in other], f"Mismatched image_ids in {split_file}"

    logits = np.stack([np.array([r["logit"] for r in rows], dtype=np.float64) for rows in per_src], axis=1)
    probs = np.stack([np.array([r["prob"] for r in rows], dtype=np.float64) for rows in per_src], axis=1)
    labels = np.array([r["label"] for r in base], dtype=np.int64)
    return base, logits, probs, labels


def build_late_fusion_for_seed(
    runs_root: Path,
    sources: list[str],
    seed: int,
) -> None:
    """Compute Exp 0 late-fusion variants for one seed."""
    val_base, val_l, val_p, val_y = _align_split_predictions(runs_root, sources, seed, "val_preds.csv")
    seen_base, seen_l, seen_p, _ = _align_split_predictions(runs_root, sources, seed, "test_seen_preds.csv")
    unseen_base, unseen_l, unseen_p, _ = _align_split_predictions(runs_root, sources, seed, "test_unseen_preds.csv")

    # Fit logistic regression stacker strictly on validation logits
    stacker = LogisticRegression(max_iter=1000, random_state=seed)
    stacker.fit(val_l, val_y)

    # Sum parameter counts & inference latencies from component runs
    total_params = 0
    total_latency = 0.0
    for src in sources:
        meta_p = runs_root / f"{src}_seed{seed}" / "eval_meta.json"
        if meta_p.is_file():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            total_params += int(meta.get("total_params") or 0)
            total_latency += float(meta.get("inference_ms_per_img") or 0.0)

    def _make_rows(base: list[dict[str, Any]], lgt: np.ndarray, prb: np.ndarray) -> list[dict[str, Any]]:
        return [
            {
                "image_id": r["image_id"],
                "generator_family": r["generator_family"],
                "label": r["label"],
                "logit": float(lv),
                "prob": float(pv),
            }
            for r, lv, pv in zip(base, lgt, prb)
        ]

    variants = {
        "exp0_mean_logit": (
            (val_l.mean(axis=1), sigmoid(val_l.mean(axis=1))),
            (seen_l.mean(axis=1), sigmoid(seen_l.mean(axis=1))),
            (unseen_l.mean(axis=1), sigmoid(unseen_l.mean(axis=1))),
        ),
        "exp0_mean_prob": (
            (np.log(np.clip(val_p.mean(axis=1), 1e-6, 1 - 1e-6) / (1 - np.clip(val_p.mean(axis=1), 1e-6, 1 - 1e-6))), val_p.mean(axis=1)),
            (np.log(np.clip(seen_p.mean(axis=1), 1e-6, 1 - 1e-6) / (1 - np.clip(seen_p.mean(axis=1), 1e-6, 1 - 1e-6))), seen_p.mean(axis=1)),
            (np.log(np.clip(unseen_p.mean(axis=1), 1e-6, 1 - 1e-6) / (1 - np.clip(unseen_p.mean(axis=1), 1e-6, 1 - 1e-6))), unseen_p.mean(axis=1)),
        ),
        "exp0_val_stack": (
            (stacker.decision_function(val_l), stacker.predict_proba(val_l)[:, 1]),
            (stacker.decision_function(seen_l), stacker.predict_proba(seen_l)[:, 1]),
            (stacker.decision_function(unseen_l), stacker.predict_proba(unseen_l)[:, 1]),
        ),
    }

    for var_name, ((vl, vp), (sl, sp), (ul, up)) in variants.items():
        out_dir = runs_root / f"{var_name}_seed{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        save_predictions_csv(_make_rows(val_base, vl, vp), out_dir / "val_preds.csv")
        save_predictions_csv(_make_rows(seen_base, sl, sp), out_dir / "test_seen_preds.csv")
        save_predictions_csv(_make_rows(unseen_base, ul, up), out_dir / "test_unseen_preds.csv")
        (out_dir / "eval_meta.json").write_text(
            json.dumps(
                {
                    "experiment": var_name,
                    "seed": seed,
                    "sources": sources,
                    "total_params": total_params,
                    "inference_ms_per_img": round(total_latency, 3),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved late-fusion {var_name} (seed={seed})", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute Exp 0 late-fusion baselines")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()

    spec = yaml.safe_load((ROOT / "configs" / "benchmark_spec.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
    sources = list(exp_cfg["experiments"]["exp0_late_fusion"]["sources"])
    seeds = args.seeds or [int(s) for s in spec["seeds"]]

    for seed in seeds:
        build_late_fusion_for_seed(ROOT / "experiments" / "runs", sources, seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
