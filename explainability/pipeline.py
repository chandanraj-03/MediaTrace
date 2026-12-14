"""Unified explainability and inference pipeline shared by Phase 6 and FastAPI."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image

from explainability.frequency_visualization import FREQUENCY_CAVEAT, compute_frequency_visuals
from explainability.gradcam import compute_gradcam_map, render_heatmap_overlay
from explainability.vit_attention import VIT_ATTENTION_CAVEAT, compute_vit_attention_maps
from models.fusion_model import MediaTraceModel
from models.human_expert import HumanExpert, human_expert_transform
from models.video_model import MediaTraceVideoModel
from preprocessing.image_preprocessing import DualStreamTransform, extract_multi_crop_tensors
from preprocessing.region_views import RegionSampler, RegionView, aggregate_region_logits
from preprocessing.video_preprocessing import SampledFrame

VALID_VIDEO_AGGREGATIONS = ("auto", "mean_logit", "max_prob", "majority_vote", "temporal")
VALID_CROP_MODES = ("center", "multi_crop", "region", "human")
_VIDEO_INFERENCE_CHUNK_SIZE = 8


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
    """Run inference plus Grad-CAM, ViT Rollout, and FFT visualizations."""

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
        region_profile: Path | None = None,
        face_cascade: Path | None = None,
        human_ckpt_path: Path | None = None,
        human_profile: Path | None = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.threshold = float(threshold)
        self.temperature = float(temperature)
        self.active_branches = active_branches
        self.transform = DualStreamTransform(is_train=False)

        self.model = MediaTraceModel(active_branches=active_branches, pretrained=False)
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(payload["model_state_dict"], strict=True)
        self.threshold = float(payload.get("val_threshold", self.threshold))
        self.temperature = float(payload.get("temperature", self.temperature))
        self.model.to(self.device)
        self.model.eval()
        self.region_sampler = RegionSampler(face_cascade)
        self.region_threshold = self.threshold
        self.region_temperature = self.temperature
        self.region_weight = 0.5
        self.region_calibrated = False
        if region_profile is not None and region_profile.is_file():
            profile = json.loads(region_profile.read_text(encoding="utf-8"))
            ckpt_hash = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
            face_hash = hashlib.sha256(face_cascade.read_bytes()).hexdigest() if face_cascade else None
            if profile.get("checkpoint_sha256") == ckpt_hash and profile.get("face_cascade_sha256") == face_hash:
                self.region_threshold = float(profile["val_threshold"])
                self.region_temperature = float(profile["temperature"])
                self.region_weight = float(profile["local_weight"])
                if not (0 < self.region_threshold < 1 and self.region_temperature > 0 and 0 <= self.region_weight <= 1):
                    raise ValueError("Invalid region calibration profile.")
                self.region_calibrated = True

        self.human_model: HumanExpert | None = None
        self.human_threshold = 0.5
        self.human_temperature = 1.0
        if human_ckpt_path is not None and human_profile is not None and human_ckpt_path.is_file() and human_profile.is_file():
            human_config = json.loads(human_profile.read_text(encoding="utf-8"))
            if human_config.get("checkpoint_sha256") != hashlib.sha256(human_ckpt_path.read_bytes()).hexdigest():
                raise ValueError("Human specialist checkpoint does not match its validation profile.")
            self.human_model = HumanExpert.from_checkpoint(human_ckpt_path, self.device)
            self.human_threshold = float(human_config["val_threshold"])
            self.human_temperature = float(human_config["temperature"])

        self.video_model: MediaTraceVideoModel | None = None
        self.video_trained_frames: int | None = None
        self.video_threshold = float(video_threshold if video_threshold is not None else self.threshold)
        self.video_temperature = float(video_temperature if video_temperature is not None else self.temperature)
        if video_ckpt_path is not None and video_ckpt_path.is_file():
            v_payload = torch.load(video_ckpt_path, map_location="cpu", weights_only=True)
            v_model = MediaTraceVideoModel(active_branches=active_branches, pretrained=False)
            v_model.load_state_dict(v_payload["model_state_dict"], strict=True)
            v_model.to(self.device)
            v_model.eval()
            self.video_model = v_model
            self.video_trained_frames = int(v_payload["num_frames"]) if v_payload.get("num_frames") else None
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

    def _score_regions(self, rgb_image: Image.Image) -> tuple[float, list[RegionView], np.ndarray, int]:
        views = self.region_sampler(rgb_image)
        logits = self._run_batched_logits(torch.stack([v.spatial for v in views]), torch.stack([v.frequency for v in views]))
        aggregate = aggregate_region_logits(logits, [v.name for v in views], self.region_weight)
        # Explain the observed region closest to the aggregate rather than implying a heatmap proves the verdict.
        representative = int(np.argmin(np.abs(logits - aggregate)))
        return aggregate, views, logits, representative

    @staticmethod
    def _region_evidence(views: list[RegionView], logits: np.ndarray, representative: int) -> list[dict[str, Any]]:
        return [{"name": v.name, "box": list(v.box), "raw_logit": round(float(logits[i]), 5),
                 "is_representative": i == representative} for i, v in enumerate(views)]

    def _human_logits(self, images: Sequence[Image.Image]) -> np.ndarray:
        if self.human_model is None:
            raise ValueError("Human-focused mode requires the imported human specialist checkpoint and profile.")
        logits = []
        with torch.inference_mode():
            for start in range(0, len(images), _VIDEO_INFERENCE_CHUNK_SIZE):
                pairs = [human_expert_transform(im) for im in images[start:start+_VIDEO_INFERENCE_CHUNK_SIZE]]
                x, rgb = (torch.stack(ts).to(self.device) for ts in zip(*pairs))
                logits.extend(self.human_model(x, rgb).flatten().cpu().tolist())
        return np.array(logits, dtype=np.float64)

    @staticmethod
    def _assessment(name: str, logit: float, threshold: float, temperature: float) -> dict[str, Any]:
        raw, cal, pred, _ = _logit_to_scores(logit, threshold, temperature)
        return {"model": name, "prediction": pred, "ai_probability_raw": round(raw, 5),
                "ai_probability_calibrated": round(cal, 5), "decision_threshold": threshold}

    def analyze_image(self, rgb_image: Image.Image, crop_mode: str = "center") -> dict[str, Any]:
        """Predict REAL/AI-GENERATED and produce base64 visual explanations + caveats."""
        evidence = []
        extra_caveats = []
        secondary = None
        primary_model = "Option C (CNN + ViT + Frequency)"
        if crop_mode == "human":
            raw_logit = float(self._human_logits([rgb_image])[0])
            threshold, temp = self.human_threshold, self.human_temperature
            scope = "human_face_image_validation"
            primary_model = "Human specialist (CNN + Frequency)"
            x_sp, x_fq = self.transform(rgb_image)
            center = float(self._run_batched_logits(x_sp.unsqueeze(0), x_fq.unsqueeze(0))[0])
            secondary = self._assessment("Option C (CNN + ViT + Frequency)", center, self.threshold, self.temperature)
            extra_caveats.append("The human specialist supplies the verdict; the independent Option C assessment and visualizations are corroborating evidence, not an explanation of the specialist's verdict.")
            extra_caveats.append("Human specialist calibration uses a historical local face dataset, not verified modern-generator or full-body benchmarks. Increased sensitivity can cause false positives.")
        elif crop_mode == "region":
            raw_logit, views, logits, rep = self._score_regions(rgb_image)
            x_sp, x_fq = views[rep].spatial, views[rep].frequency
            threshold, temp = self.region_threshold, self.region_temperature
            scope = "region_image_validation" if self.region_calibrated else "unvalidated_region_aggregation"
            evidence = self._region_evidence(views, logits, rep)
            extra_caveats.append(f"Region scan combined {len(views)} views; explanations show '{views[rep].name}', not the entire image.")
            if not self.region_calibrated:
                extra_caveats.append("Region aggregation has no matching validation profile; its scores use center-model calibration as a provisional estimate.")
        elif crop_mode == "center":
            x_sp, x_fq = self.transform(rgb_image)
            raw_logit = float(self._run_batched_logits(x_sp.unsqueeze(0), x_fq.unsqueeze(0))[0])
            threshold, temp = self.threshold, self.temperature
            scope = "center_image_validation"
        else:
            raise ValueError(f"Unsupported image crop mode: {crop_mode}")
        if crop_mode != "human" and self.human_model is not None:
            human_logit = float(self._human_logits([rgb_image])[0])
            secondary = self._assessment("Human specialist (CNN + Frequency)", human_logit, self.human_threshold, self.human_temperature)
            extra_caveats.append("The separate human specialist is relevant only to human-face content; disagreement is not proof that either model is correct.")
        x_sp_b = x_sp.unsqueeze(0).to(self.device)
        x_fq_b = x_fq.unsqueeze(0).to(self.device)

        raw_prob, cal_prob, pred_label, confidence = _logit_to_scores(
            raw_logit, threshold, temp
        )
        visuals_b64, caveats = self._build_visuals_and_caveats(x_sp_b, x_fq_b, extra_caveats=extra_caveats)

        return {
            "media_type": "image",
            "prediction": pred_label,
            "ai_probability_raw": round(raw_prob, 5),
            "ai_probability_calibrated": round(cal_prob, 5),
            "confidence": round(confidence, 5),
            "decision_threshold": threshold,
            "temperature": round(temp, 5),
            "analysis_mode": crop_mode,
            "calibration_scope": scope,
            "region_evidence": evidence,
            "primary_model": primary_model,
            "secondary_assessment": secondary,
            "raw_logit": round(raw_logit, 5),
            "active_branches": ["cnn", "frequency"] if crop_mode == "human" else list(self.active_branches),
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
        aggregation: str = "auto",
        crop_mode: str = "center",
    ) -> dict[str, Any]:
        """Batch-process sampled video frames as a group and aggregate frame predictions."""
        if not frames:
            raise ValueError("At least one sampled video frame is required.")
        if aggregation not in VALID_VIDEO_AGGREGATIONS:
            raise ValueError(f"Unsupported aggregation '{aggregation}'. Allowed: {VALID_VIDEO_AGGREGATIONS}")
        if crop_mode not in VALID_CROP_MODES:
            raise ValueError(f"Unsupported crop_mode '{crop_mode}'. Allowed: {VALID_CROP_MODES}")
        if aggregation == "auto":
            aggregation = "temporal" if self.video_model is not None and crop_mode == "center" else "mean_logit"
        if aggregation == "temporal" and crop_mode == "human":
            raise ValueError("Human specialist is image-trained; use mean logit or another frame aggregation.")

        n_frames = len(frames)
        region_evidence: list[dict[str, Any]] = []
        region_groups = []
        secondary = None
        primary_model = "Option C (CNN + ViT + Frequency)"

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
            scope = "temporal_video_validation"
            primary_model = "MediaTrace temporal video model"
        else:
            eff_threshold, eff_temp = self.threshold, self.temperature
            explain_model = self.model
            scope = "image_calibration_only_video_unvalidated"
            if crop_mode == "human":
                eff_threshold, eff_temp = self.human_threshold, self.human_temperature
                primary_model = "Human specialist (CNN + Frequency)"
                scope = "human_image_calibration_only_video_unvalidated"
                frame_logits = self._human_logits([sf.image for sf in frames])
                sp_list, fq_list = zip(*(self.transform(sf.image) for sf in frames))
                x_sp_all, x_fq_all = torch.stack(sp_list), torch.stack(fq_list)
                option_c_logits = self._run_batched_logits(x_sp_all, x_fq_all)
                secondary = self._assessment("Option C mean-frame logit (CNN + ViT + Frequency)", float(option_c_logits.mean()), self.threshold, self.temperature)
            elif crop_mode == "region":
                eff_threshold, eff_temp = self.region_threshold, self.region_temperature
                # Stream each frame's regions instead of materializing all frames x crops on GPU.
                region_groups = [self._score_regions(sf.image) for sf in frames]
                frame_logits = np.array([group[0] for group in region_groups])
            elif crop_mode == "multi_crop":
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

            if crop_mode == "region":
                _, views, logits, crop_idx = region_groups[rep_pos]
                rep_sp_tensor = views[crop_idx].spatial.unsqueeze(0).to(self.device)
                rep_fq_tensor = views[crop_idx].frequency.unsqueeze(0).to(self.device)
                region_evidence = self._region_evidence(views, logits, crop_idx)
            elif crop_mode == "multi_crop":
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
        if aggregation != "temporal":
            video_caveats += ("No video-domain calibration was applied: frame aggregation scores are provisional image-model estimates, not verified video probabilities.",)
        elif self.video_trained_frames is not None and n_frames != self.video_trained_frames:
            scope = "temporal_frame_count_unvalidated"
            video_caveats += (f"Temporal checkpoint was validated with {self.video_trained_frames} frames, but this input uses {n_frames}; scores may be less reliable.",)
        if crop_mode == "human":
            video_caveats += ("Human specialist supplies the per-frame verdicts. Independent Option C visualizations describe only its representative frame, not the human specialist's decision.",)
        if region_evidence:
            video_caveats += ("Region coverage includes portrait-oriented tiles and any available face proposals; the representative crop is shown in the visualizations.",)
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
            "decision_threshold": eff_threshold,
            "temperature": round(eff_temp, 5),
            "raw_logit": round(agg_logit, 5),
            "analysis_mode": "temporal" if aggregation == "temporal" else crop_mode,
            "calibration_scope": scope,
            "region_evidence": region_evidence,
            "primary_model": primary_model,
            "secondary_assessment": secondary,
            "active_branches": ["cnn", "frequency"] if crop_mode == "human" else list(self.active_branches),
            "frame_results": frame_results,
            "visuals_png_b64": visuals_b64,
            "caveats": caveats,
        }
