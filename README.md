# MediaTrace — Multi-Branch AI-Generated Image & Video Forensics

Multi-branch media forensics system classifying images and videos as `REAL` or `AI-GENERATED` by combining spatial, global-attention, and frequency-domain cues with visual explainability and calibrated confidence reporting.

## GPU server training

Use [SERVER_TRAINING.md](SERVER_TRAINING.md) for the image and video commands, CSV layout, validation checks, epoch recovery and deployment. The server trainers use the original Option C checkpoint, support separate human-only manifests with GenImage replay and save adapted weights separately. Option C is the default UI selection so the older human specialist cannot silently replace the new weights.

## Architecture

### Image Forensics (`MediaTraceModel`)
1. **Branch A — CNN (`resnet50`, `IMAGENET1K_V2`):** Captures local texture, edge, and upsampling/generation artifacts (+ **Grad-CAM**).
2. **Branch B — Vision Transformer (`vit_tiny_patch16_224`):** Captures global spatial relationships and long-range structural inconsistencies (+ **Attention Rollout**).
3. **Branch C — Frequency Analysis (`GroupNorm` Spectral CNN):** Computes on-the-fly GPU 2D Hann-windowed FFT log-magnitude spectra (`RGB + Luminance`) and 1D Radially Averaged Power Spectrum (**RAPS**) profiles, with reflect-padding for images smaller than `224x224`.
4. **Fusion Head:** L2-normalizes each `256`-dim branch projection before fusion into a calibrated binary classifier (plus standalone and pairwise ablation support across `exp0`–`exp7`).

### Video Forensics (`MediaTraceVideoModel`)
- Uniformly samples frames from uploaded or manifest-indexed video clips (`.mp4`, `.webm`, `.mov`, `.avi`, `.mkv`).
- Supports both frame-level aggregation (`mean_logit`, `max_prob`, `majority_vote`) with `center` or `multi_crop` evaluation and learned **temporal modeling** (`temporal` mode) via `TemporalAttentionPool` and inter-frame feature-difference cues.

### Human-focused mode (December 2026)

MediaTrace now supports an independent, previously trained **CNN + FFT human specialist** from the local Option B multidomain experiment, alongside the original three-branch Option C model. The specialist can be selected in the UI for human images/videos (or via `crop_mode=human`). General images should use `center` (Option C). Each image result also reports the other model's independent score; conflicting results are not resolved by an invented weighted average. In specialist mode the displayed heatmaps come from **Option C**, not the specialist's decision. Human-focused video mode aggregates sampled human-specialist frame scores; it is **not** a trained temporal detector.

The archived specialist face validation logs (1,440 samples) set the raw threshold and temperature. On its archived held-out face test predictions (3,947 samples), switching from the original mixed-domain threshold of 0.34 to the face-only validation threshold of 0.01 changed AI recall from **47.89% to 69.08%** and accuracy from **70.33% to 71.09%**. Real-image false positives increased from 136/1,961 (6.94%) to 527/1,961 (26.87%). These are recomputed historical scores, not newly tested modern-human or video performance. The checkpoint was imported with a strict state-dict check and its profile is bound to its SHA-256 digest. See [human expert profile](reports/human_expert_profile.json).

`crop_mode=region` performs center + up to four portrait/landscape/square-aware native-region views, plus up to two face proposals if an optional OpenCV Haar cascade XML is configured via `MEDIATRACE_FACE_CASCADE`. Without XML it uses geometry, not face detection. The FFT input is cropped from native pixels. Region mode is experimental: a deterministic 720-image GenImage sample found unseen-generator recall of 79.17% versus 85.00% for center, so it is not the general default. Its separate validation profile is recorded in [region evaluation](reports/region_evaluation.json). Re-run `scripts/evaluate_region_views.py` when changing the checkpoint or cascade.

The specialist weights are local (ignored by Git); to restore them from the earlier project:

```powershell
.venv\Scripts\python.exe scripts\import_human_expert.py --source D:\fake01_cnn
```

For true Option C adaptation, restore the original labeled human image files or supply your own audited multidomain manifest (fully generated images and real images, both classes in train/val/test_face; group identities and generator/source families across splits). The old manifest currently points to the missing `D:\fake01_cnn\Dataset` folder. Train on a balanced mixture of human and general data with consistent class-independent compression/resize augmentation, and evaluate the two domains separately:

```powershell
.venv\Scripts\python.exe training\finetune_human.py --human-root D:\path\to\face_dataset --batch-size 4
$env:MEDIATRACE_CKPT = "checkpoints/option_c_human_adapted.pt"
```

The new checkpoint is saved separately with its validation threshold/temperature. For video, collect labeled real and fully generated human clips and use a manifest with held-out generator and subject/source groups (do not split frames from one clip across sets):

```powershell
.venv\Scripts\python.exe training\train_video.py --manifest-csv D:\path\to\video_manifest.csv --data-root D:\path\to\videos --init-ckpt checkpoints\option_c_human_adapted.pt --batch-size 1 --num-frames 8 --grad-accum 8
```

Restart the API after importing/training any checkpoint. Auto video aggregation selects a trained temporal checkpoint when loaded in general mode; otherwise it explicitly uses image-trained frame scores. No trained temporal video checkpoint is currently available. No image or video verdict constitutes proof of authenticity.

## Hardware & Environment Target

- **GPU:** NVIDIA GeForce RTX 3050 6GB (`6144 MiB` VRAM)
- **OS / Runtime:** Windows, Python `3.12` managed via `uv` (`torch` / `torchvision` CUDA 12.6)
- **Training Precision:** Mixed precision (`FP16`) with gradient accumulation (`effective_batch_size = 32`)

## Repository Structure

```text
├── api/                # FastAPI serving layer (/health, /api/v1/analyze, /api/v1/report) & HTML/JSON report builder
├── configs/            # YAML specs for branches, experiments (exp0–exp7), preprocessing, and benchmarks
├── datasets/           # GenImage subset fetching, split preparation, multidomain manifest builder, manifests/
├── explainability/     # ExplainabilityPipeline, Grad-CAM, ViT Attention Rollout, FFT/RAPS visualization, Deletion/Insertion faithfulness
├── frontend/           # React + Vite web UI for image & video upload, heatmaps, frame scores, and report downloads
├── models/             # CNN, ViT, Frequency, Fusion (MediaTraceModel), ClassificationHead, and Video (MediaTraceVideoModel) modules
├── preprocessing/      # Image/video decoding, EXIF stripping, GPU FFT/RAPS, dataset loaders, and robustness perturbations
├── reports/            # Saved evaluation reports, benchmark JSON/CSVs, RAPS baseline, and reliability plots
├── scripts/            # Environment check, dataset audit, explainability eval, and final report generation
├── tests/              # Unit and integration tests (API, data, env smoke, explainability, models, training, video temporal)
└── training/           # Training engine, standalone/fusion/late-fusion/video trainers, calibration, and robustness evaluation
```

## Setup & Reproduction Commands

```powershell
# 1. Install pinned CUDA environment
uv sync --python 3.12

# 2. Hardware, disk & FP16 VRAM verification
.venv\Scripts\python.exe scripts\check_env.py

# 3. Dataset integrity, leakage & forensic shortcut audit
.venv\Scripts\python.exe scripts\audit_dataset.py

# 4. Standalone branches (Exp 1-3) + Late-Fusion baseline (Exp 0)
.venv\Scripts\python.exe training\train_branch.py --exp all
.venv\Scripts\python.exe training\late_fusion.py

# 5. Pairwise (Exp 4-6) & 3-Branch Fusion (Exp 7) Stage 1 + Stage 2
.venv\Scripts\python.exe training\train_fusion.py --exp all

# 6. Optional: Fine-tune temporal video model initialized from an image checkpoint
.venv\Scripts\python.exe training\train_video.py --data-dir <path-to-videos>

# 7. Explainability panels, REAL RAPS baseline & Deletion/Insertion faithfulness
.venv\Scripts\python.exe scripts\run_explainability_eval.py

# 8. Calibration, per-generator & JPEG/Resize/Noise/Crop robustness evaluation
.venv\Scripts\python.exe training\evaluate.py --robustness

# 9. Compile final evaluation summary & run test suite
.venv\Scripts\python.exe scripts\generate_final_report.py
.venv\Scripts\python.exe -m pytest -q
```

## Running the Web Application

```powershell
# Terminal 1: FastAPI backend
.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2: React UI (Vite)
cd frontend
npm install
npm run dev
```

### API Endpoints & Upload Limits
- `GET /health` — Model, checkpoint, device, active branches, and temporal model readiness status.
- `POST /api/v1/analyze` - Analyzes an uploaded **image** (`JPEG`, `PNG`, `WEBP`, up to `10 MB`, `<= 40M` pixels, EXIF stripped) or **video** (`.mp4`, `.webm`, `.mov`, `.avi`, `.mkv`, up to `50 MB`). `crop_mode` supports `center` (default), `human`, `region`, or legacy video-only `multi_crop`. Video requests accept `num_frames` (`1-32`, default `12`), `aggregation` (`auto`, `mean_logit`, `max_prob`, `majority_vote`, `temporal`). Video frame aggregation is explicitly marked unvalidated unless the temporal model is used.
- `POST /api/v1/report` — Runs analysis and exports a downloadable `html` or `json` forensic report.

Environment overrides: `MEDIATRACE_CKPT` (image checkpoint path) and `MEDIATRACE_VIDEO_CKPT` (optional temporal video checkpoint path).

## Benchmark & Evaluation Summary

Image evaluation uses the frozen, SHA-256 checksummed, JPEG-harmonized (`Q=90`, `subsampling=0`) benchmark in `datasets/manifests/genimage_clean_manifest.csv` (`13,595` images across `4` seen and `4` unseen generator families), with `datasets/build_multidomain_manifest.py` supporting combined GenImage + local face dataset manifests (`multidomain_manifest.csv`).

Full multi-seed metrics, per-generator breakdowns, JPEG/resize/noise/crop robustness sweeps, and Grad-CAM / ViT Rollout Deletion & Insertion faithfulness scores are documented in [reports/EVALUATION_REPORT.md](reports/EVALUATION_REPORT.md).

## Research Guardrails & Limitations

- All reported metrics derive directly from logged runs under `experiments/runs/` and `reports/`.
- Explainability maps (Grad-CAM, ViT Attention Rollout, FFT Spectrum, RAPS) highlight correlated model sensitivities and do **not** constitute causal proof of manipulation.
- Confidence scores are validation-temperature-scaled estimates, not guaranteed ground-truth probabilities.
- JPEG `Q=90` harmonization attenuates extreme high-frequency signals relative to raw uncompressed PNGs, and resolution/aspect-ratio differences across datasets remain a measurable metadata factor (reported alongside `>=224` subset metrics).
