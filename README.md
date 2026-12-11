# MediaTrace — Option C (CNN + Vision Transformer + Frequency Analysis)

Multi-branch image-forensics research prototype classifying images as `REAL` or `AI-GENERATED` by combining:

1. **Branch A (CNN):** Pretrained `ResNet50` (`IMAGENET1K_V2`) for local texture, edge, and generation artifact features (+ Grad-CAM).
2. **Branch B (ViT):** Lightweight pretrained `ViT-Tiny` (`vit_tiny_patch16_224`) for global visual relationships (+ Attention Rollout).
3. **Branch C (Frequency):** On-the-fly GPU 2D Hann-windowed FFT log-magnitude spectrum (RGB + Luminance) and 1D Radially Averaged Power Spectrum (RAPS) processed by a `GroupNorm` Spectral CNN.

## Hardware & Environment Target

- **GPU:** NVIDIA GeForce RTX 3050 6GB (`6144 MiB` VRAM)
- **OS / Runtime:** Windows, Python `3.12` managed via `uv`
- **Training Precision:** Mixed precision (`FP16`) with gradient accumulation (`effective_batch_size = 32`)

## Setup & Reproduction Commands

```powershell
# 1. Install pinned CUDA environment
uv sync --python 3.12

# 2. Phase 1: Hardware, disk & FP16 VRAM verification
.venv\Scripts\python.exe scripts\check_env.py

# 3. Phase 2: Dataset integrity, leakage & forensic shortcut audit
.venv\Scripts\python.exe scripts\audit_dataset.py

# 4. Phase 3: Standalone branches (Exp 1-3) + Late-Fusion baseline (Exp 0)
.venv\Scripts\python.exe training\train_branch.py --exp all
.venv\Scripts\python.exe training\late_fusion.py

# 5. Phases 4 & 5: Pairwise (Exp 4-6) & Complete Option C (Exp 7) Stage 1 + Stage 2
.venv\Scripts\python.exe training\train_fusion.py --exp all

# 6. Phase 6: Explainability panels, REAL RAPS baseline & Deletion/Insertion faithfulness
.venv\Scripts\python.exe scripts\run_explainability_eval.py

# 7. Phase 7: Calibration, per-generator & JPEG/Resize/Noise/Crop robustness evaluation
.venv\Scripts\python.exe training\evaluate.py --robustness

# 8. Phase 9: Compile final evaluation summary & verify tests
.venv\Scripts\python.exe scripts\generate_final_report.py
.venv\Scripts\python.exe -m pytest -q
```

## Running the Web Application (Phase 8)

```powershell
# Terminal 1: FastAPI backend
.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2: React UI (Vite)
cd frontend
npm install
npm run dev
```

## Dataset Parity with Option B

Option C uses the frozen, SHA-256 checksummed, JPEG-harmonized (`Q=90`, `subsampling=0`) benchmark in `datasets/manifests/genimage_clean_manifest.csv` (`13,595` images across `4` seen and `4` unseen generator families), resolving `rel_path` relative to `datasets/processed/genimage_clean/`.

## Research Guardrails

- No fabricated or extrapolated metrics; all reported results derive directly from saved runs under `experiments/runs/` and `reports/`.
- Explainability maps (Grad-CAM, ViT Attention Rollout, FFT Spectrum, RAPS) highlight correlated model sensitivities and do **not** constitute causal proof.
- Model confidence outputs are validation-temperature-scaled estimates, not guaranteed ground-truth probabilities.
- Do not expand scope to video or audio.
