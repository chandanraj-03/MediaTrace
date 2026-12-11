"""Phase 6 batch explainability visuals, REAL RAPS baseline, and Deletion/Insertion faithfulness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image

from explainability.faithfulness import evaluate_spatial_faithfulness
from explainability.frequency_visualization import compute_real_raps_baseline
from explainability.pipeline import ExplainabilityPipeline
from models.fusion_model import MediaTraceModel
from preprocessing.dataset import create_dataloader, load_manifest_rows
from preprocessing.image_preprocessing import load_rgb_image_stripped


def _save_panel_figure(res: dict, title: str, out_png: Path) -> None:
    import base64
    import io

    keys = [
        ("original_224", "Input (224x224)"),
        ("cnn_gradcam", "CNN Grad-CAM"),
        ("vit_attention", "ViT Attention Rollout"),
        ("fft_spectrum", "2D FFT Magnitude"),
        ("raps_profile", "1D RAPS Profile"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2))
    for ax, (k, label) in zip(axes, keys):
        raw = base64.b64decode(res["visuals_png_b64"][k])
        img = Image.open(io.BytesIO(raw))
        ax.imshow(img)
        ax.set_title(label, fontsize=10)
        ax.axis("off")

    fig.suptitle(
        f"{title} | Pred: {res['prediction']} (Cal Conf={res['confidence']:.3f})",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 6 explainability and faithfulness checks")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--faithfulness-n", type=int, default=100)
    parser.add_argument("--samples-per-class", type=int, default=3)
    args = parser.parse_args()

    spec = yaml.safe_load((ROOT / "configs" / "benchmark_spec.yaml").read_text(encoding="utf-8"))
    manifest_csv = ROOT / spec["manifest_csv"]
    sha_file = ROOT / spec["manifest_sha256"]
    data_root = ROOT / spec["data_root"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Compute REAL RAPS validation baseline
    val_loader = create_dataloader(
        manifest_csv, data_root, "val", batch_size=8, num_workers=2, is_train=False, sha256_file=sha_file
    )
    raps_npz = ROOT / "reports" / "real_raps_baseline.npz"
    compute_real_raps_baseline(val_loader, raps_npz, device=device)
    print(f"Saved REAL RAPS baseline -> {raps_npz}", flush=True)

    # 2. Load Option C checkpoint + val-fitted threshold & temperature
    ckpt = ROOT / "checkpoints" / f"exp7_option_c_stage2_seed{args.seed}.pt"
    metrics_json = ROOT / "experiments" / "runs" / f"exp7_option_c_stage2_seed{args.seed}" / "metrics.json"
    if not ckpt.is_file():
        ckpt = ROOT / "checkpoints" / f"exp7_option_c_stage1_seed{args.seed}.pt"
        metrics_json = ROOT / "experiments" / "runs" / f"exp7_option_c_stage1_seed{args.seed}" / "metrics.json"

    m_data = json.loads(metrics_json.read_text(encoding="utf-8")) if metrics_json.is_file() else {}
    threshold = float(m_data.get("val_threshold", 0.5))
    temperature = float(m_data.get("temperature", 1.0))

    pipe = ExplainabilityPipeline(
        ckpt_path=ckpt,
        active_branches=("cnn", "vit", "frequency"),
        threshold=threshold,
        temperature=temperature,
        real_raps_npz=raps_npz,
        device=device,
    )

    # 3. Render sample explanation panels from test_seen & test_unseen
    seen_rows = load_manifest_rows(manifest_csv, split="test_seen", sha256_file=sha_file)
    unseen_rows = load_manifest_rows(manifest_csv, split="test_unseen", sha256_file=sha_file)
    picks = (
        [r for r in seen_rows if r["label"] == "0"][: args.samples_per_class]
        + [r for r in seen_rows if r["label"] == "1"][: args.samples_per_class]
        + [r for r in unseen_rows if r["label"] == "1"][: args.samples_per_class]
    )
    for idx, row in enumerate(picks):
        rgb, _ = load_rgb_image_stripped(data_root / row["rel_path"])
        res = pipe.analyze_image(rgb)
        lbl_str = "REAL" if row["label"] == "0" else "AI"
        out_png = ROOT / "reports" / "samples" / f"sample_{idx:02d}_{row['split']}_{row['generator_family']}_{lbl_str}.png"
        _save_panel_figure(res, f"{row['split']} | {row['generator_family']} | GT={lbl_str}", out_png)

    # 4. Run Deletion/Insertion Faithfulness AUC on N test_seen images
    seen_loader = create_dataloader(
        manifest_csv, data_root, "test_seen", batch_size=8, num_workers=2, is_train=False, sha256_file=sha_file
    )
    model = MediaTraceModel(active_branches=("cnn", "vit", "frequency"), pretrained=False)
    payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model_state_dict"], strict=True)

    faith_gradcam = evaluate_spatial_faithfulness(
        model, seen_loader, device=device, method="gradcam", max_images=args.faithfulness_n
    )
    faith_vit = evaluate_spatial_faithfulness(
        model, seen_loader, device=device, method="vit_rollout", max_images=args.faithfulness_n
    )
    out_faith = {
        "checkpoint": ckpt.name,
        "gradcam": faith_gradcam,
        "vit_rollout": faith_vit,
    }
    faith_path = ROOT / "reports" / "explainability_faithfulness.json"
    faith_path.write_text(json.dumps(out_faith, indent=2), encoding="utf-8")
    print(json.dumps(out_faith, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
