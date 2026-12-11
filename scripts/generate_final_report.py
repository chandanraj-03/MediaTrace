"""Compile all verified Phase 1-7 JSON/CSV artifacts into reports/EVALUATION_REPORT.md."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    reports = ROOT / "reports"
    env_p = reports / "phase1_env_report.json"
    audit_p = reports / "dataset_audit.json"
    bench_p = reports / "final_benchmark_summary.json"
    per_gen_p = reports / "per_generator_summary.csv"
    rob_p = reports / "robustness_summary.csv"
    faith_p = reports / "explainability_faithfulness.json"

    lines: list[str] = [
        "# MediaTrace — Option C Final Reproducible Evaluation Report",
        "",
        "All metrics below are generated directly from logged hardware, audit, training, and evaluation runs on `genimage_clean` (`13,595` images).",
        "",
    ]

    if env_p.is_file():
        env = json.loads(env_p.read_text(encoding="utf-8"))
        gpu = env.get("gpu", {})
        lines += [
            "## 1. Environment & Hardware Baseline",
            f"- **GPU:** {gpu.get('name')} ({gpu.get('total_vram_mb')} MB VRAM)",
            f"- **Runtime:** Python {env.get('python_version')}, PyTorch {env.get('torch_version')}, CUDA {env.get('cuda_runtime_version')}",
            "",
        ]

    if audit_p.is_file():
        aud = json.loads(audit_p.read_text(encoding="utf-8"))
        m_full = aud.get("metadata_shortcut_probe_full", {})
        m_ge = aud.get("metadata_shortcut_probe_ge224", {})
        lines += [
            "## 2. Dataset Integrity & Shortcut Audit",
            f"- **Manifest SHA-256:** `{aud.get('manifest_sha256')}`",
            f"- **Missing / Corrupt Files:** {aud['file_integrity_and_distribution']['missing_files']} / {aud['file_integrity_and_distribution']['corrupt_files']}",
            f"- **Cross-Split Leakage (ID / SHA-256 / pHash):** {aud['leakage_checks']['duplicate_id_across_splits']} / {aud['leakage_checks']['duplicate_sha256_across_splits']} / {aud['leakage_checks']['phash_near_dups_across_splits']}",
            f"- **Metadata-Only Shortcut AUC (Full):** Val={m_full.get('val_auc')}, Seen={m_full.get('test_seen_auc')}, Unseen={m_full.get('test_unseen_auc')}",
            f"- **Metadata-Only Shortcut AUC (>=224):** Val={m_ge.get('val_auc')}, Seen={m_ge.get('test_seen_auc')}, Unseen={m_ge.get('test_unseen_auc')}",
            "- **Interpretation:** Even after JPEG Q=90 format harmonization, fixed square AI generator resolutions vs. varied real aspect ratios remain a measurable metadata signal; both full and `>=224` subset metrics are reported below.",
            "",
        ]

    if bench_p.is_file():
        bench = json.loads(bench_p.read_text(encoding="utf-8"))
        lines += [
            "## 3. Multi-Seed Ablation Summary (Mean +/- Std across Seeds)",
            "",
            "| Experiment | Params | Seen Acc | Seen AUC | Unseen Acc | Unseen AUC | Unseen >=224 AUC | Unseen ECE | Peak VRAM (MB) | Latency (ms/img) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in bench.get("experiments", []):
            def fmt(k: str) -> str:
                m = r.get(f"{k}_mean")
                s = r.get(f"{k}_std")
                if m is None:
                    return "-"
                return f"{m:.4f} +/- {s:.4f}" if s is not None else f"{m:.4f}"

            lines.append(
                f"| `{r['experiment']}` | {r.get('params_total', '-')} | {fmt('seen_acc')} | {fmt('seen_auc')} | "
                f"{fmt('unseen_acc')} | {fmt('unseen_auc')} | {fmt('unseen_ge224_auc')} | {fmt('unseen_ece')} | "
                f"{r.get('peak_vram_mb_mean') or '-'} | {r.get('inference_ms_per_img_mean') or '-'} |"
            )
        lines.append("")

    if per_gen_p.is_file():
        with open(per_gen_p, "r", newline="", encoding="utf-8") as f:
            pg_rows = list(csv.DictReader(f))
        lines += [
            "## 4. Per-Generator Breakdown (Option C Stage 2 vs. Standalone Branches)",
            "",
            "| Experiment | Split | Generator | Acc (Mean) | ROC-AUC (Mean +/- Std) | F1 (Mean) |",
            "| :--- | :--- | :--- | ---: | ---: | ---: |",
        ]
        focus = {"exp1_cnn", "exp2_vit", "exp3_frequency", "exp0_mean_prob", "exp7_option_c_stage1", "exp7_option_c_stage2"}
        for r in pg_rows:
            if r["experiment"] in focus:
                lines.append(
                    f"| `{r['experiment']}` | {r['split']} | {r['generator']} | {float(r['acc_mean']):.4f} | "
                    f"{float(r['auc_mean']):.4f} +/- {float(r['auc_std']):.4f} | {float(r['f1_mean']):.4f} |"
                )
        lines.append("")

    if rob_p.is_file():
        with open(rob_p, "r", newline="", encoding="utf-8") as f:
            rob_rows = list(csv.DictReader(f))
        lines += [
            "## 5. Robustness Perturbation Summary (Seed 42)",
            "",
            "| Experiment | Split | Perturbation | Param | Accuracy | ROC-AUC | ECE |",
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: |",
        ]
        focus = {"exp1_cnn", "exp2_vit", "exp3_frequency", "exp7_option_c_stage2"}
        for r in rob_rows:
            if r["experiment"] in focus:
                lines.append(
                    f"| `{r['experiment']}` | {r['split']} | {r['perturbation']} | {r['param']} {r['interp']} | "
                    f"{float(r['accuracy']):.4f} | {float(r['roc_auc']):.4f} | {float(r['ece']):.4f} |"
                )
        lines.append("")

    if faith_p.is_file():
        faith = json.loads(faith_p.read_text(encoding="utf-8"))
        gc = faith.get("gradcam", {})
        vt = faith.get("vit_rollout", {})
        lines += [
            "## 6. Explainability Faithfulness (Deletion / Insertion AUC)",
            f"- **Grad-CAM (n={gc.get('n_images')}):** Deletion AUC = {gc.get('deletion_auc')} (Random={gc.get('random_deletion_auc')}), Insertion AUC = {gc.get('insertion_auc')} (Random={gc.get('random_insertion_auc')})",
            f"- **ViT Rollout (n={vt.get('n_images')}):** Deletion AUC = {vt.get('deletion_auc')} (Random={vt.get('random_deletion_auc')}), Insertion AUC = {vt.get('insertion_auc')} (Random={vt.get('random_insertion_auc')})",
            "",
        ]

    lines += [
        "## 7. Known Limitations & Research Caveats",
        "- `genimage_clean` is harmonized to JPEG Q=90 (4:4:4), attenuating extreme high-frequency signals above the Q=90 quantization cutoff relative to raw PNGs.",
        "- Real ImageNet images have varied resolutions/aspect ratios while AI generators emit fixed square dimensions (`128x128` BigGAN up to `1024x1024` Midjourney).",
        "- Grad-CAM, ViT Attention Rollout, and FFT visualizations reveal correlated model sensitivities rather than causal proof of manipulation.",
        "",
    ]

    out_md = reports / "EVALUATION_REPORT.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated final report -> {out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
