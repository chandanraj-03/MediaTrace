"""Unified explainability and inference pipeline shared by Phase 6 and FastAPI."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image

from explainability.frequency_visualization import FREQUENCY_CAVEAT, compute_frequency_visuals
from explainability.gradcam import compute_gradcam_map, render_heatmap_overlay
from explainability.vit_attention import VIT_ATTENTION_CAVEAT, compute_vit_attention_maps
from models.fusion_model import MediaTraceModel
from models.video_model import MediaTraceVideoModel
from preprocessing.image_preprocessing import DualStreamTransform, extract_multi_crop_tensors
from preprocessing.video_preprocessing import SampledFrame

VALID_VIDEO_AGGREGATIONS = ("mean_logit", "max_prob", "majority_vote", "temporal")
VALID_CROP_MODES = ("center", "multi_crop")
_VIDEO_INFERENCE_CHUNK_SIZE = 16


def _rgb_array_to_png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_thumbnail_b64(img: Image.Image, max_side: int = 160) -> str:
    thumb = img.copy()
    thumb.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _bytes_to_b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _logit_to_scores(
    raw_logit: float,
    threshold: float,
    temperature: float,
) -> tuple[float, float, str, float]:
    raw_prob = float(1.0 / (1.0 + np.exp(-np.clip(raw_logit, -50.0, 50.0))))
    cal_prob = float(1.0 / (1.0 + np.exp(-np.clip(raw_logit / temperature, -50.0, 50.0))))
    pred_label = "AI-GENERATED" if raw_prob >= threshold else "REAL"
    confidence = cal_prob if pred_label == "AI-GENERATED" else (1.0 - cal_prob)
    return raw_prob, cal_prob, pred_label, confidence


def _tensor_to_224_rgb(x_spatial: torch.Tensor) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406], device=x_spatial.device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x_spatial.device).view(3, 1, 1)
    img = (x_spatial[0] * std + mean).clamp(0.0, 1.0)
    return (img.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)


class ExplainabilityPipeline:
    """Run Option C inference plus Grad-CAM, ViT Rollout, and FFT visualizations."""

    def __init__(
        self,
        ckpt_path: Path,
        active_branches: tuple[str, ...] = ("cnn", "vit", "frequency"),
        threshold: float = 0.5,
        temperature: float = 1.0,
        real_raps_npz: Path | None = None,
        device: torch.device | None = None,
        video_ckpt_path: Path | None = None,
        video_threshold: float | None = None,
        video_temperature: float | None = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.threshold = float(threshold)
        self.temperature = float(temperature)
        self.active_branches = active_branches
        self.transform = DualStreamTransform(is_train=False)

        self.model = MediaTraceModel(active_branches=active_branches, pretrained=False)
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(payload["model_state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()

        self.video_model: MediaTraceVideoModel | None = None
        self.video_threshold = float(video_threshold if video_threshold is not None else threshold)
        self.video_temperature = float(video_temperature if video_temperature is not None else temperature)
        if video_ckpt_path is not None and video_ckpt_path.is_file():
            v_payload = torch.load(video_ckpt_path, map_location="cpu", weights_only=True)
            v_model = MediaTraceVideoModel(active_branches=active_branches, pretrained=False)
            v_model.load_state_dict(v_payload["model_state_dict"], strict=True)
            v_model.to(self.device)
            v_model.eval()
            self.video_model = v_model
            self.video_threshold = float(v_payload.get("val_threshold", self.video_threshold))
            self.video_temperature = float(v_payload.get("temperature", self.video_temperature))

        self.real_raps_baseline: dict[str, np.ndarray] | None = None
        if real_raps_npz is not None and real_raps_npz.is_file():
            npz = np.load(real_raps_npz)
            self.real_raps_baseline = {"mean": npz["mean"], "std": npz["std"]}

    def _build_visuals_and_caveats(
        self,
        x_sp_single: torch.Tensor,
        x_fq_single: torch.Tensor,
        extra_caveats: Sequence[str] = (),
        explain_model: MediaTraceModel | None = None,
    ) -> tuple[dict[str, str], list[str]]:
        target_model = explain_model or self.model
        rgb_224 = _tensor_to_224_rgb(x_sp_single)
        visuals_b64: dict[str, str] = {
            "original_224": _bytes_to_b64(_rgb_array_to_png_bytes(rgb_224)),
        }
        caveats: list[str] = list(extra_caveats) + [
            "Confidence scores are model estimates derived from validation temperature scaling, not guaranteed ground-truth probabilities.",
            "Visual explanations highlight correlated spatial or frequency patterns inside the model and do not prove causal manipulation.",
        ]

        if "cnn" in target_model.branches:
            cam_map, _ = compute_gradcam_map(target_model, x_sp_single, x_fq_single)
            cam_overlay = render_heatmap_overlay(rgb_224, cam_map)
            visuals_b64["cnn_gradcam"] = _bytes_to_b64(_rgb_array_to_png_bytes(cam_overlay))

        if "vit" in target_model.branches:
            vit_res = compute_vit_attention_maps(target_model, x_sp_single)
            vit_overlay = render_heatmap_overlay(rgb_224, vit_res["rollout_map"])  # type: ignore[arg-type]
            visuals_b64["vit_attention"] = _bytes_to_b64(_rgb_array_to_png_bytes(vit_overlay))
            caveats.append(VIT_ATTENTION_CAVEAT)

        if "frequency" in target_model.branches:
            freq_mod = target_model.branches["frequency"]
            freq_vis = compute_frequency_visuals(
                x_fq_single,
                extractor=freq_mod.fft_extractor,  # type: ignore[arg-type]
                real_raps_baseline=self.real_raps_baseline,
            )
            visuals_b64["fft_spectrum"] = _bytes_to_b64(_rgb_array_to_png_bytes(freq_vis["fft_heatmap_rgb"]))  # type: ignore[arg-type]
            visuals_b64["raps_profile"] = _bytes_to_b64(freq_vis["raps_plot_png"])  # type: ignore[arg-type]
            caveats.append(FREQUENCY_CAVEAT)

        return visuals_b64, caveats

    def analyze_image(self, rgb_image: Image.Image) -> dict[str, Any]:
        """Predict REAL/AI-GENERATED and produce base64 visual explanations + caveats."""
        x_sp, x_fq = self.transform(rgb_image)
        x_sp_b = x_sp.unsqueeze(0).to(self.device)
        x_fq_b = x_fq.unsqueeze(0).to(self.device)

        with torch.no_grad():
            details = self.model.forward_with_details(x_sp_b, x_fq_b)
            raw_logit = float(details["logits"][0, 0].cpu())  # type: ignore[index]

        raw_prob, cal_prob, pred_label, confidence = _logit_to_scores(
            raw_logit, self.threshold, self.temperature
        )
        visuals_b64, caveats = self._build_visuals_and_caveats(x_sp_b, x_fq_b)

        return {
            "media_type": "image",
            "prediction": pred_label,
            "ai_probability_raw": round(raw_prob, 5),
            "ai_probability_calibrated": round(cal_prob, 5),
            "confidence": round(confidence, 5),
            "decision_threshold": round(self.threshold, 5),
            "temperature": round(self.temperature, 5),
            "raw_logit": round(raw_logit, 5),
            "active_branches": list(self.active_branches),
            "visuals_png_b64": visuals_b64,
            "caveats": caveats,
        }

    def _run_batched_logits(
        self,
        x_sp_all: torch.Tensor,
        x_fq_all: torch.Tensor,
    ) -> np.ndarray:
        logit_chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, x_sp_all.shape[0], _VIDEO_INFERENCE_CHUNK_SIZE):
                end = start + _VIDEO_INFERENCE_CHUNK_SIZE
                details = self.model.forward_with_details(
                    x_sp_all[start:end].to(self.device),
                    x_fq_all[start:end].to(self.device),
                )
                logits_np = details["logits"][:, 0].detach().cpu().numpy()  # type: ignore[index]
                logit_chunks.append(logits_np)
        return np.concatenate(logit_chunks, axis=0).astype(np.float64)

    def analyze_video_frames(
        self,
        frames: Sequence[SampledFrame],
        aggregation: str = "mean_logit",
        crop_mode: str = "center",
    ) -> dict[str, Any]:
        """Batch-process sampled video frames as a group and aggregate frame predictions."""
        if not frames:
            raise ValueError("At least one sampled video frame is required.")
        if aggregation not in VALID_VIDEO_AGGREGATIONS:
            raise ValueError(f"Unsupported aggregation '{aggregation}'. Allowed: {VALID_VIDEO_AGGREGATIONS}")
        if crop_mode not in VALID_CROP_MODES:
            raise ValueError(f"Unsupported crop_mode '{crop_mode}'. Allowed: {VALID_CROP_MODES}")

        n_frames = len(frames)

        # Temporal video model path (when trained MediaTraceVideoModel checkpoint is loaded)
        if aggregation == "temporal":
            if self.video_model is None:
                raise ValueError("Temporal aggregation requested, but no video checkpoint is loaded.")
            sp_list: list[torch.Tensor] = []
            fq_list: list[torch.Tensor] = []
            for sf in frames:
                x_sp, x_fq = self.transform(sf.image)
                sp_list.append(x_sp)
                fq_list.append(x_fq)
            x_sp_seq = torch.stack(sp_list, dim=0).unsqueeze(0).to(self.device)  # [1, T, 3, 224, 224]
            x_fq_seq = torch.stack(fq_list, dim=0).unsqueeze(0).to(self.device)
            with torch.no_grad():
                v_out = self.video_model.forward_with_details(x_sp_seq, x_fq_seq)
            agg_logit = float(v_out["logits"][0, 0].cpu())
            frame_logits = v_out["frame_logits"][0].cpu().numpy().astype(np.float64)
            temp_weights = v_out["temporal_weights"][0].cpu().numpy().astype(np.float64)
            eff_threshold, eff_temp = self.video_threshold, self.video_temperature
            raw_prob, cal_prob, pred_label, confidence = _logit_to_scores(agg_logit, eff_threshold, eff_temp)

            rep_pos = int(np.argmax(temp_weights))
            rep_sp_tensor = x_sp_seq[0, rep_pos : rep_pos + 1]
            rep_fq_tensor = x_fq_seq[0, rep_pos : rep_pos + 1]
            explain_model = self.video_model.backbone
        else:
            eff_threshold, eff_temp = self.threshold, self.temperature
            explain_model = self.model
            if crop_mode == "multi_crop":
                sp_groups: list[torch.Tensor] = []
                fq_groups: list[torch.Tensor] = []
                for sf in frames:
                    x_sp_5, x_fq_5 = extract_multi_crop_tensors(sf.image)
                    sp_groups.append(x_sp_5)
                    fq_groups.append(x_fq_5)
                x_sp_flat = torch.cat(sp_groups, dim=0)  # [N*5, 3, 224, 224]
                x_fq_flat = torch.cat(fq_groups, dim=0)
                crop_logits = self._run_batched_logits(x_sp_flat, x_fq_flat).reshape(n_frames, 5)
                if aggregation == "max_prob":
                    frame_logits = crop_logits.max(axis=1)
                else:
                    frame_logits = crop_logits.mean(axis=1)
            else:
                sp_tensors: list[torch.Tensor] = []
                fq_tensors: list[torch.Tensor] = []
                for sf in frames:
                    x_sp, x_fq = self.transform(sf.image)
                    sp_tensors.append(x_sp)
                    fq_tensors.append(x_fq)
                x_sp_all = torch.stack(sp_tensors, dim=0)
                x_fq_all = torch.stack(fq_tensors, dim=0)
                frame_logits = self._run_batched_logits(x_sp_all, x_fq_all)

            frame_preds_tmp: list[str] = []
            for fl in frame_logits:
                _, _, pl, _ = _logit_to_scores(float(fl), eff_threshold, eff_temp)
                frame_preds_tmp.append(pl)

            if aggregation == "mean_logit":
                agg_logit = float(np.mean(frame_logits))
                raw_prob, cal_prob, pred_label, confidence = _logit_to_scores(agg_logit, eff_threshold, eff_temp)
            elif aggregation == "max_prob":
                agg_logit = float(np.max(frame_logits))
                raw_prob, cal_prob, pred_label, confidence = _logit_to_scores(agg_logit, eff_threshold, eff_temp)
            else:  # majority_vote
                ai_indices = [i for i, p in enumerate(frame_preds_tmp) if p == "AI-GENERATED"]
                real_indices = [i for i, p in enumerate(frame_preds_tmp) if p == "REAL"]
                if len(ai_indices) > len(real_indices):
                    agg_logit = float(np.mean(frame_logits[ai_indices]))
                    raw_prob, cal_prob, _, _ = _logit_to_scores(agg_logit, eff_threshold, eff_temp)
                    pred_label = "AI-GENERATED"
                    confidence = cal_prob
                elif len(real_indices) > len(ai_indices):
                    agg_logit = float(np.mean(frame_logits[real_indices]))
                    raw_prob, cal_prob, _, _ = _logit_to_scores(agg_logit, eff_threshold, eff_temp)
                    pred_label = "REAL"
                    confidence = 1.0 - cal_prob
                else:
                    agg_logit = float(np.mean(frame_logits))
                    raw_prob, cal_prob, pred_label, confidence = _logit_to_scores(
                        agg_logit, eff_threshold, eff_temp
                    )

            if pred_label == "AI-GENERATED":
                rep_pos = int(np.argmax(frame_logits))
            else:
                rep_pos = int(np.argmin(np.abs(frame_logits - agg_logit)))

            if crop_mode == "multi_crop":
                # Visualize the highest-scoring crop (AI) or center crop (4) on representative frame
                crop_idx = int(np.argmax(crop_logits[rep_pos])) if pred_label == "AI-GENERATED" else 4
                flat_idx = rep_pos * 5 + crop_idx
                rep_sp_tensor = x_sp_flat[flat_idx : flat_idx + 1].to(self.device)
                rep_fq_tensor = x_fq_flat[flat_idx : flat_idx + 1].to(self.device)
            else:
                rep_sp_tensor = x_sp_all[rep_pos : rep_pos + 1].to(self.device)
                rep_fq_tensor = x_fq_all[rep_pos : rep_pos + 1].to(self.device)

        frame_preds: list[str] = []
        frame_raw_probs: list[float] = []
        frame_cal_probs: list[float] = []
        frame_confs: list[float] = []
        for fl in frame_logits:
            rp, cp, pl, cf = _logit_to_scores(float(fl), eff_threshold, eff_temp)
            frame_raw_probs.append(rp)
            frame_cal_probs.append(cp)
            frame_preds.append(pl)
            frame_confs.append(cf)

        rep_frame = frames[rep_pos]
        model_desc = (
            "MediaTraceVideoModel (temporal attention + frame-difference head)"
            if aggregation == "temporal"
            else f"image-trained MediaTraceModel (crop_mode='{crop_mode}', no temporal/motion training)"
        )
        video_caveats = (
            f"Video prediction aggregates {n_frames} uniformly sampled frames via '{aggregation}' using {model_desc}.",
            "Lossy video codecs (H.264/HEVC/VP9) and domain shift to unseen modern video generators can affect frame-level spatial/FFT scores.",
            f"Grad-CAM, ViT Attention Rollout, FFT, and RAPS visualizations below correspond to representative frame #{rep_frame.frame_index} ({rep_frame.timestamp_sec:.2f}s).",
        )
        visuals_b64, caveats = self._build_visuals_and_caveats(
            rep_sp_tensor,
            rep_fq_tensor,
            extra_caveats=video_caveats,
            explain_model=explain_model,
        )

        frame_results = [
            {
                "frame_index": sf.frame_index,
                "timestamp_sec": sf.timestamp_sec,
                "prediction": frame_preds[i],
                "ai_probability_raw": round(frame_raw_probs[i], 5),
                "ai_probability_calibrated": round(frame_cal_probs[i], 5),
                "confidence": round(frame_confs[i], 5),
                "raw_logit": round(float(frame_logits[i]), 5),
                "is_representative": i == rep_pos,
                "thumbnail_b64": _make_thumbnail_b64(sf.image),
            }
            for i, sf in enumerate(frames)
        ]

        return {
            "media_type": "video",
            "aggregation_method": (
                aggregation if (crop_mode == "center" or aggregation == "temporal") else f"{aggregation}+{crop_mode}"
            ),
            "representative_frame_index": rep_frame.frame_index,
            "prediction": pred_label,
            "ai_probability_raw": round(raw_prob, 5),
            "ai_probability_calibrated": round(cal_prob, 5),
            "confidence": round(confidence, 5),
            "decision_threshold": round(eff_threshold, 5),
            "temperature": round(eff_temp, 5),
            "raw_logit": round(agg_logit, 5),
            "active_branches": list(self.active_branches),
            "frame_results": frame_results,
            "visuals_png_b64": visuals_b64,
            "caveats": caveats,
        }
