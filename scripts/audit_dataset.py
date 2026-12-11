"""Phase 2 dataset integrity, leakage, and forensic shortcut audit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import yaml
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from preprocessing.dataset import verify_manifest_checksum


def _hamming_hex(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def check_cross_split_leakage(rows: list[dict[str, Any]], phash_threshold: int = 5) -> dict[str, Any]:
    """Verify zero duplicate image_id, sha256, or near-duplicate pHash across splits."""
    by_id: dict[str, set[str]] = defaultdict(set)
    by_sha: dict[str, set[str]] = defaultdict(set)
    split_phashes: dict[str, list[int]] = defaultdict(list)

    for r in rows:
        by_id[r["image_id"]].add(r["split"])
        by_sha[r["sha256"]].add(r["split"])
        split_phashes[r["split"]].append(int(r["phash"], 16))

    id_leaks = sum(1 for s in by_id.values() if len(s) > 1)
    sha_leaks = sum(1 for s in by_sha.values() if len(s) > 1)

    # Vectorized exact cross-split Hamming check via lookup table
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    splits = sorted(split_phashes.keys())
    phash_cross_leaks = 0
    for i, s1 in enumerate(splits):
        arr1 = np.array(split_phashes[s1], dtype=np.uint64)
        for s2 in splits[i + 1 :]:
            arr2 = np.array(split_phashes[s2], dtype=np.uint64)
            # Chunked xor to keep peak memory small
            for start in range(0, len(arr1), 512):
                chunk = arr1[start : start + 512, None]
                xor = np.bitwise_xor(chunk, arr2[None, :]).view(np.uint8).reshape(chunk.shape[0], arr2.shape[0], 8)
                dists = lut[xor].sum(axis=2)
                if int((dists <= phash_threshold).sum()) > 0:
                    phash_cross_leaks += int((dists <= phash_threshold).sum())

    seen_gens = {r["generator_family"] for r in rows if r["split"] in {"train", "val", "test_seen"}}
    unseen_gens = {r["generator_family"] for r in rows if r["split"] == "test_unseen"}
    gen_overlap = sorted(seen_gens & unseen_gens)

    return {
        "duplicate_id_across_splits": id_leaks,
        "duplicate_sha256_across_splits": sha_leaks,
        "phash_near_dups_across_splits": phash_cross_leaks,
        "seen_generators": sorted(seen_gens),
        "unseen_generators": sorted(unseen_gens),
        "generator_overlap": gen_overlap,
    }


def verify_files_and_metadata(rows: list[dict[str, Any]], data_root: Path) -> dict[str, Any]:
    """Decode every image to confirm zero corruption and summarize format/resolution skew."""
    missing = 0
    corrupt = 0
    exif_counts: Counter[tuple[str, bool]] = Counter()
    format_counts: Counter[tuple[str, str]] = Counter()
    small_counts: Counter[tuple[str, bool]] = Counter()
    per_gen_dims: dict[tuple[str, str], list[int]] = defaultdict(list)

    for r in rows:
        p = data_root / r["rel_path"]
        if not p.is_file():
            missing += 1
            continue
        try:
            with Image.open(p) as img:
                img.verify()
            with Image.open(p) as img:
                w, h = img.size
                fmt = img.format or "UNKNOWN"
                has_exif = bool(img.info.get("exif"))
        except Exception:
            corrupt += 1
            continue

        lbl = r["label"]
        exif_counts[(lbl, has_exif)] += 1
        format_counts[(lbl, fmt)] += 1
        small_counts[(lbl, min(w, h) < 224)] += 1
        per_gen_dims[(r["generator_family"], lbl)].append(min(w, h))

    return {
        "total_rows": len(rows),
        "missing_files": missing,
        "corrupt_files": corrupt,
        "format_by_label": {f"label={k[0]}|{k[1]}": v for k, v in sorted(format_counts.items())},
        "exif_by_label": {f"label={k[0]}|exif={k[1]}": v for k, v in sorted(exif_counts.items())},
        "min_dim_lt_224_by_label": {f"label={k[0]}|lt224={k[1]}": v for k, v in sorted(small_counts.items())},
        "generator_min_dim_summary": {
            f"{g}|label={l}": {
                "count": len(vals),
                "min": min(vals),
                "median": float(np.median(vals)),
                "max": max(vals),
                "pct_lt_224": round(100.0 * sum(v < 224 for v in vals) / len(vals), 2),
            }
            for (g, l), vals in sorted(per_gen_dims.items())
        },
    }


def _rows_to_meta_features(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    feats = []
    labels = []
    for r in rows:
        w = float(r["width"])
        h = float(r["height"])
        sz = float(r["file_size_bytes"])
        feats.append([
            w,
            h,
            w / max(h, 1.0),
            sz,
            sz / max(w * h, 1.0),
            1.0 if min(w, h) < 224.0 else 0.0,
        ])
        labels.append(int(r["label"]))
    return np.asarray(feats, dtype=np.float64), np.asarray(labels, dtype=np.int64)


def run_metadata_shortcut_probe(rows: list[dict[str, Any]], min_dim_filter: int | None = None) -> dict[str, Any]:
    """Train LogisticRegression purely on file metadata to quantify shortcut signal."""
    subset = [
        r for r in rows
        if min_dim_filter is None or min(int(r["width"]), int(r["height"])) >= min_dim_filter
    ]
    train_rows = [r for r in subset if r["split"] == "train"]
    x_tr, y_tr = _rows_to_meta_features(train_rows)

    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    clf.fit(x_tr, y_tr)

    results: dict[str, Any] = {"n_train": len(train_rows)}
    for split in ["val", "test_seen", "test_unseen"]:
        sp_rows = [r for r in subset if r["split"] == split]
        x_sp, y_sp = _rows_to_meta_features(sp_rows)
        probs = clf.predict_proba(x_sp)[:, 1]
        results[f"{split}_auc"] = round(float(roc_auc_score(y_sp, probs)), 4)
        results[f"{split}_n"] = len(sp_rows)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 2 integrity and shortcut audit")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "benchmark_spec.yaml")
    parser.add_argument("--out-json", type=Path, default=ROOT / "reports" / "dataset_audit.json")
    args = parser.parse_args()

    spec = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    manifest_csv = ROOT / spec["manifest_csv"]
    sha_file = ROOT / spec["manifest_sha256"]
    data_root = ROOT / spec["data_root"]

    manifest_sha = verify_manifest_checksum(manifest_csv, sha_file)
    with open(manifest_csv, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    leakage = check_cross_split_leakage(rows)
    integrity = verify_files_and_metadata(rows, data_root)
    meta_full = run_metadata_shortcut_probe(rows, min_dim_filter=None)
    meta_ge224 = run_metadata_shortcut_probe(rows, min_dim_filter=224)

    alert_thresh = float(spec["evaluation"]["metadata_auc_alert"])
    report = {
        "manifest_csv": str(manifest_csv),
        "manifest_sha256": manifest_sha,
        "leakage_checks": leakage,
        "file_integrity_and_distribution": integrity,
        "metadata_shortcut_probe_full": meta_full,
        "metadata_shortcut_probe_ge224": meta_ge224,
        "shortcut_alert_threshold": alert_thresh,
        "shortcut_detected_full": any(
            meta_full[k] > alert_thresh for k in ["val_auc", "test_seen_auc", "test_unseen_auc"]
        ),
        "shortcut_detected_ge224": any(
            meta_ge224[k] > alert_thresh for k in ["val_auc", "test_seen_auc", "test_unseen_auc"]
        ),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

    if (
        integrity["missing_files"] > 0
        or integrity["corrupt_files"] > 0
        or leakage["duplicate_id_across_splits"] > 0
        or leakage["duplicate_sha256_across_splits"] > 0
        or leakage["phash_near_dups_across_splits"] > 0
        or len(leakage["generator_overlap"]) > 0
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
