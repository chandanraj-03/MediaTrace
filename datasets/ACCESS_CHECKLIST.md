# MediaTrace Dataset Access & Licensing Checklist (Phase 0)

> **Rule (`suggestion.txt` §4):** Verify access, license/terms, formats, size, and generator coverage before training. Do not assume random splitting or unlabeled splits support cross-generator claims.

## Candidate Datasets Summary

| Dataset | Source / URL | Access Method | License / Terms | Size & Resolution | Generators Covered | Role in MediaTrace | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Local `Dataset/`** *(likely Kaggle: Deepfake and Real Images — Manjil Karki)* | Local `d:\fake01_cnn\Dataset` (cf. `kaggle.com/datasets/manjilkarki/deepfake-and-real-images`) | Already on disk (`190,335` `.jpg` files) | Verify exact license on source Kaggle page before publication | `190,335` images (`Train`: `70,001` Fake / `70,001` Real; `val`: `19,641` Fake / `19,787` Real; `Test`: `5,492` Fake / `5,413` Real); sampled `256×256` JPEG | **Unspecified in directory/filenames** (`real_*.jpg`, `fake_*.jpg`; face-domain) | Initial pipeline verification & single-benchmark baseline **only** (cannot support cross-generator held-out testing without verified generator labels) | **On disk — needs Phase 2 audit & license confirmation** |
| **GenImage** | [github.com/GenImage-Dataset/GenImage](https://github.com/GenImage-Dataset/GenImage) / [genimage-dataset.github.io](https://genimage-dataset.github.io/) | Official Google Drive / Baidu links (GitHub README) or segmented Hugging Face / Kaggle subset mirrors | **CC BY-NC-SA 4.0** (non-commercial research/academic use only) + dataset terms | Full: >1M pairs (~`655 GB`); **Subset needed** (e.g., `4k–8k` per generator) | **8 generators:** Midjourney, SD v1.4, SD v1.5, ADM, GLIDE, Wukong, VQDM, BigGAN | **Primary multi-generator benchmark** for seen-generator training + strictly held-out unseen-generator evaluation | **Pending subset download / mirror check** |
| **ForenSynths (CNNDetection)** | [github.com/PeterWang512/CNNDetection](https://github.com/PeterWang512/CNNDetection) | Direct archive download scripts (`7z`) in official GitHub repo | **CC BY-NC-SA 4.0** (non-commercial research/academic use) | Hundreds of GB full; modular per-generator test archives | ProGAN (train/val) + StyleGAN, StyleGAN2, BigGAN, CycleGAN, StarGAN, GauGAN, CRN, IMLE, SITD, SAN, DeepFakes | **Secondary / GAN-family cross-generator test set** (modular test sets useful if GenImage mirror is slow) | **Pending access verification** |
| **CIFAKE** | [kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) | Kaggle CLI / web download | **CC BY 4.0 / CC BY-NC 4.0** (verify on Kaggle listing) | `120,000` images (`32×32`, ~1–1.3 GB) | Single generator: Stable Diffusion v1.4 vs CIFAR-10 | **Excluded as main dataset** (`32×32` too small for high-res FFT & single-generator only). Optional pipeline sanity check only. | **Explicitly deprioritized** |

---

## Phase 0 / Phase 2 Verification Action Items

1. **Local `Dataset/` Provenance Check:** Confirm with the project owners that `d:\fake01_cnn\Dataset` is the Kaggle *Deepfake and Real Images* dataset (`190,335` images), verify its exact Kaggle license text, and confirm whether all images are cropped faces without generator tags.
2. **GenImage Subset Selection & Storage Check:** Verified local free disk space: `D:\` has **`154.12 GB` free** (`202.62 GB` total) and `C:\` has **`25.92 GB` free** (`272.54 GB` total). The full ~`655 GB` GenImage release will **not** fit on disk; download only selected individual generator subsets/splits (e.g., `SD v1.4`, `Midjourney`, `ADM`, `BigGAN` as seen generators; `VQDM`, `Wukong`, or `GLIDE` as held-out unseen generators, capped well under `~40–60 GB`).
3. **Shortcut Risk Pre-Check (Mandatory in `dataset_audit.py`):**
   - For GenImage / ForenSynths / local `Dataset/`: inspect format (`JPEG` vs `PNG`), JPEG quantization quality, and image resolution distributions **per class (`Real` vs `Fake`) and per generator**.
   - Note that GenImage real images (ImageNet JPEGs) and some AI generator outputs (PNG or different JPEG quality) often differ in compression format; matched normalization (e.g., consistent JPEG re-encoding or matched resolution cropping) must be verified before training.
