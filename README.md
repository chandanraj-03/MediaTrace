# MediaTrace — Multimodal AI Media Forensics

MediaTrace is a research-oriented framework for detecting AI-generated images and synthetic speech using complementary forensic features, pretrained representations, calibrated predictions and adaptive reliability fusion.

## Project Status

The research methodology, literature review, architecture design and initial prototype infrastructure have been developed. The repository retains an earlier image/video experimental implementation. The following image and speech architecture represents the proposed research extension; implementation and validation of its new components remain pending.

## Proposed Architecture

### Image Forensics

- **Branch A — CLIP (ViT-B/16):** Frozen image encoder extracting 512-dimensional visual embeddings, followed by an MLP (512 → 128 → 1).
- **Branch B — DCT and SRM:** Frequency-domain coefficients and spatial residual features processed by a lightweight CNN to identify subtle forensic artifacts.
- **Diagnostic tests:** JPEG recompression, resizing and blurring; optional patch-level analysis.

### Speech Forensics

- **Branch A — wav2vec 2.0 Base:** Frozen speech encoder extracting 768-dimensional frame representations. Masked mean and standard deviation pooling produce 1,536 features for an MLP (1536 → 128 → 1).
- **Branch B — LFCC and log-spectral features:** Complementary acoustic representations processed by a lightweight CNN.
- **Preprocessing:** 16 kHz mono audio, four-second windows and two-second stride.
- **Diagnostic tests:** MP3 compression, controlled noise and resampling; optional segment-level analysis.

### BC-PARF

Budget-Constrained Perturbation-Aware Reliability Fusion is the proposed shared decision framework for both modalities independently.

1. Obtain initial branch predictions and input-quality measurements.
2. Measure signed prediction changes under controlled transformations.
3. Estimate branch correctness from available evidence.
4. Normalize reliability weights and fuse branch logits.
5. Calibrate the fused prediction using temperature scaling.
6. Select additional tests according to expected loss reduction and processing cost.
7. Return likely authentic, likely synthetic or inconclusive, with an evidence trace.

## Repository Structure

The existing directory layout is retained. New research components are intended to be integrated into these directories; their presence is not implied by the directory names.

```text
MediaTrace/
├── api/              # Existing FastAPI serving infrastructure; controller integration planned
├── configs/          # Experiment and preprocessing configuration
├── datasets/         # Dataset preparation and manifests
├── experiments/      # Experimental runs
├── explainability/   # Existing visualization infrastructure; evidence trace planned
├── frontend/         # Existing React + Vite interface; speech support planned
├── models/           # Existing model modules; CLIP, wav2vec and BC-PARF extensions planned
├── preprocessing/    # Existing media processing; DCT, SRM and LFCC extensions planned
├── reports/          # Existing prototype evaluation reports
├── scripts/          # Environment checks, dataset auditing and reporting utilities
├── tests/            # Software tests; new architecture tests planned
├── training/         # Existing training infrastructure; reliability and selector training planned
├── pyproject.toml    # Python dependencies and configuration
├── uv.lock           # Locked dependency versions
└── README.md
```

## Datasets and Evaluation Plan

| Modality | Primary dataset | External evaluation |
| --- | --- | --- |
| Image | GenImage | UniversalFakeDetect benchmark |
| Speech | ASVspoof 2019 LA | ASVspoof 2021 DF |

Planned evaluation includes unseen-generator generalization, compression and noise robustness, accuracy, F1, AUROC, speech EER, calibration error, Brier score, selective risk, coverage and inference latency. Ablations will compare individual branches, equal fusion, conventional learned fusion, signed perturbation responses, exhaustive testing and adaptive selection.

## Hardware & Environment Target

- Python, PyTorch, OpenCLIP, torchaudio, OpenCV, librosa and scikit-learn (target research stack).
- FastAPI backend and React + Vite frontend.
- Frozen pretrained encoders, cached embeddings and mixed precision where validated.

- Existing prototype environment: Windows, Python 3.12 via `uv`, PyTorch/torchvision CUDA 12.6, RTX 3050 6GB target, FP16 and gradient accumulation (effective batch size 32). These settings are not validated for the proposed architecture.

## Setup & Reproduction Commands

These are the original prototype commands, retained unchanged. They do not train the proposed CLIP, speech or BC-PARF components.

```powershell
# 1. Install pinned CUDA environment
uv sync --python 3.12

# 2. Hardware, disk & FP16 VRAM verification
.venv\Scripts\python.exe scripts\check_env.py

# 3. Dataset integrity, leakage & forensic shortcut audit
.venv\Scripts\python.exe scripts\audit_dataset.py

# 4. Standalone branches and late-fusion baseline
.venv\Scripts\python.exe training\train_branch.py --exp all
.venv\Scripts\python.exe training\late_fusion.py

# 5. Pairwise and three-branch fusion
.venv\Scripts\python.exe training\train_fusion.py --exp all

# 6. Optional legacy video experiment (outside current research scope)
.venv\Scripts\python.exe training\train_video.py --data-dir <path-to-videos>

# 7. Explainability evaluation
.venv\Scripts\python.exe scripts\run_explainability_eval.py

# 8. Calibration and robustness evaluation
.venv\Scripts\python.exe training\evaluate.py --robustness

# 9. Compile evaluation summary and run tests
.venv\Scripts\python.exe scripts\generate_final_report.py
.venv\Scripts\python.exe -m pytest -q
```

## Running the Web Application

The following commands are retained from the existing repository documentation. They launch the earlier prototype, not the proposed BC-PARF architecture.

```powershell
uv sync --python 3.12
.venv\Scripts\python.exe scripts\check_env.py
.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In a separate terminal:

```powershell
cd frontend
npm install
npm run dev
```

### API Endpoints & Upload Limits

The following describes the existing prototype API, not the planned speech and BC-PARF integration.

- `GET /health` — Model, checkpoint, device, active branches and temporal model readiness.
- `POST /api/v1/analyze` — Image upload (`JPEG`, `PNG`, `WEBP`, up to 10 MB and 40 million pixels, EXIF stripped) or legacy video upload (`.mp4`, `.webm`, `.mov`, `.avi`, `.mkv`, up to 50 MB). Video options: `num_frames` (1–32, default 12), `aggregation` (`mean_logit`, `max_prob`, `majority_vote`, `temporal`), `crop_mode` (`center`, `multi_crop`).
- `POST /api/v1/report` — Analysis and downloadable HTML or JSON forensic report.

Environment overrides: `MEDIATRACE_CKPT` (image checkpoint) and `MEDIATRACE_VIDEO_CKPT` (optional legacy temporal checkpoint).

Planned API extensions include speech upload validation, modality routing, adaptive forensic testing, calibrated three-way decisions and evidence traces. These extensions are not yet verified in the source code.

## Research Progress

| Component | Status |
| --- | --- |
| Literature review and research gap identification | Completed |
| Image and speech architecture design | Completed |
| BC-PARF mathematical formulation | Completed |
| Initial frontend and backend infrastructure | Existing prototype |
| Initial image experiments | Existing prototype; see reports |
| CLIP and DCT/SRM branch integration | Planned |
| wav2vec and LFCC branch integration | Planned |
| Reliability estimator and adaptive test selector | Planned |
| End-to-end evaluation of proposed architecture | Pending |

## Benchmark & Evaluation Summary

### Existing prototype benchmark

The original repository documents a frozen, SHA-256 checksummed, JPEG-harmonized (`Q=90`, `subsampling=0`) benchmark in `datasets/manifests/genimage_clean_manifest.csv`, containing 13,595 images across four seen and four unseen generator families. `datasets/build_multidomain_manifest.py` supports combined GenImage and local face dataset manifests (`multidomain_manifest.csv`).

Multi-seed metrics, per-generator breakdowns, JPEG/resize/noise/crop robustness sweeps and Grad-CAM / ViT rollout deletion and insertion scores are documented in [reports/EVALUATION_REPORT.md](reports/EVALUATION_REPORT.md). These results belong to the earlier ResNet50, ViT-Tiny and FFT/RAPS prototype, not CLIP or BC-PARF.

### Proposed research benchmark

The proposed pilot uses 10,000 samples per modality, with expansion to 25,000 per modality subject to dataset availability and profiling. Planned expanded split: 12,000 training, 2,000 branch validation, 4,000 reliability/selector development, 2,000 calibration and 5,000 independent test samples. Official protocols and source/speaker grouping take precedence. Compare signed responses against scalar stability and adaptive testing against fixed, random and exhaustive testing at comparable cost and coverage. No new benchmark results are claimed.

## Research Guardrails & Limitations

Earlier experimental results are retained in [reports/EVALUATION_REPORT.md](reports/EVALUATION_REPORT.md). They apply to the earlier prototype and are not performance claims for the proposed architecture.

MediaTrace is a forensic decision-support framework, not proof of media authenticity. Calibration and generalization must be evaluated independently. Video detection is outside the current research scope and remains a possible future extension.

- All prototype metrics must be traceable to logged runs under `experiments/runs/` and `reports/`.
- Grad-CAM, attention rollout, FFT and RAPS visualizations indicate model sensitivities, not causal proof.
- Temperature-scaled confidence is an estimate and may degrade under dataset shift.
- JPEG Q=90 harmonization attenuates high-frequency signals; resolution and aspect-ratio shortcuts require auditing.
- Proposed diagnostic transformations must preserve the class label; severe degradation requires separate evaluation.
- BC-PARF must be evaluated against matched-cost and matched-coverage baselines before claiming improvements or novelty.
- The proposed system returns inconclusive when evidence is insufficient and no worthwhile feasible test remains.
