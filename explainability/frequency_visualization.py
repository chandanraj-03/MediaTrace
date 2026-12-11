"""2D FFT log-magnitude heatmap and 1D RAPS visualization utilities."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from preprocessing.fft_processing import FFTFeatureExtractor


FREQUENCY_CAVEAT = (
    "2D FFT magnitude and 1D RAPS visualize spectral energy distributions after preprocessing/JPEG encoding; "
    "spectral peaks or roll-off differences are statistical indicators, not standalone proof of AI generation."
)


@torch.no_grad()
def compute_frequency_visuals(
    x_freq: torch.Tensor,
    extractor: FFTFeatureExtractor | None = None,
    real_raps_baseline: dict[str, np.ndarray] | None = None,
) -> dict[str, object]:
    """Generate 2D centered FFT heatmap RGB (`224x224x3`) and 1D RAPS PNG bytes."""
    ext = extractor or FFTFeatureExtractor(patch_size=224, raps_bins=112).to(x_freq.device)
    spec_2d, raps_1d = ext(x_freq)

    # Luminance channel (index 3) normalized to [0, 255] for visualization
    lum_spec = spec_2d[0, 3].detach().cpu().numpy()
    lo, hi = float(np.percentile(lum_spec, 1.0)), float(np.percentile(lum_spec, 99.5))
    scaled = np.clip((lum_spec - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    heat_bgr = cv2.applyColorMap((scaled * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO)
    fft_heatmap_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

    raps_vec = raps_1d[0].detach().cpu().numpy()
    raps_plot_png = render_raps_plot_bytes(raps_vec, baseline=real_raps_baseline)

    return {
        "fft_heatmap_rgb": fft_heatmap_rgb,
        "raps_vector": raps_vec,
        "raps_plot_png": raps_plot_png,
        "caveat": FREQUENCY_CAVEAT,
    }


def render_raps_plot_bytes(
    raps_vec: np.ndarray,
    baseline: dict[str, np.ndarray] | None = None,
) -> bytes:
    """Render 1D Radially Averaged Power Spectrum curve compared against optional REAL baseline."""
    radii = np.arange(len(raps_vec))
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    if baseline is not None and "mean" in baseline and "std" in baseline:
        mean_r = baseline["mean"]
        std_r = baseline["std"]
        ax.plot(radii, mean_r, color="#1f77b4", linestyle="--", linewidth=1.6, label="Val REAL Mean")
        ax.fill_between(radii, mean_r - std_r, mean_r + std_r, color="#1f77b4", alpha=0.18, label="Val REAL +/-1 SD")

    ax.plot(radii, raps_vec, color="#d62728", linewidth=2.0, label="Input Sample")
    ax.set_xlabel("Spatial Frequency Radius (bins)")
    ax.set_ylabel("Normalized Log-Magnitude")
    ax.set_title("1D Radially Averaged Power Spectrum (RAPS)")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140)
    plt.close(fig)
    return buf.getvalue()


def compute_real_raps_baseline(
    loader: torch.utils.data.DataLoader,
    out_npz: Path,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Compute and cache mean/std 1D RAPS profile on REAL validation samples."""
    ext = FFTFeatureExtractor(patch_size=224, raps_bins=112).to(device)
    vecs: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            mask = batch["label"] == 0
            if not mask.any():
                continue
            x_fq = batch["x_freq"][mask].to(device)
            _, raps = ext(x_fq)
            vecs.append(raps.cpu().numpy())

    arr = np.concatenate(vecs, axis=0)
    mean_v = arr.mean(axis=0)
    std_v = arr.std(axis=0)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, mean=mean_v, std=std_v)
    return {"mean": mean_v, "std": std_v}
