"""Deduplicate (SHA-256 + pHash Hamming<=5), normalize formats, and freeze split manifests."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

# Lookup table for fast popcount of uint8 bytes
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _phash_hex_to_uint64(hex_str: str) -> int:
    return int(hex_str, 16)


def _min_hamming_distance(candidate: int, existing_arr: np.ndarray) -> int:
    """Exact minimum Hamming distance between one 64-bit hash and an array of uint64 hashes."""
    if existing_arr.size == 0:
        return 64
    xor = np.bitwise_xor(existing_arr, np.uint64(candidate))
    xor_bytes = xor.view(np.uint8).reshape(-1, 8)
    dists = _POPCOUNT_LUT[xor_bytes].sum(axis=1)
    return int(dists.min())


def deduplicate_rows(
    rows: list[dict[str, Any]],
    phash_threshold: int = 5,
    split_priority: dict[str, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Globally remove exact SHA-256 and near-duplicate pHash rows across all splits.

    Priority ensures test splits retain clean unique samples first or train retains
    them deterministically without any cross-split leakage.
    """
    if split_priority is None:
        split_priority = {"test_unseen": 0, "test_seen": 1, "val": 2, "train": 3}

    ordered = sorted(
        rows,
        key=lambda r: (split_priority.get(r["split"], 9), r["generator_family"], int(r["label"]), r["rel_path"]),
    )

    seen_sha: set[str] = set()
    accepted_phashes: list[int] = []
    accepted_np = np.empty((0,), dtype=np.uint64)
    kept: list[dict[str, Any]] = []
    dropped_sha = 0
    dropped_phash = 0

    for idx, row in enumerate(ordered):
        sha = row["sha256"]
        if sha in seen_sha:
            dropped_sha += 1
            continue

        ph_int = _phash_hex_to_uint64(row["phash"])
        if accepted_np.size > 0 and _min_hamming_distance(ph_int, accepted_np) <= phash_threshold:
            dropped_phash += 1
            continue

        seen_sha.add(sha)
        accepted_phashes.append(ph_int)
        # Rebuild vectorized numpy buffer periodically to avoid O(N^2) Python append overhead
        if len(accepted_phashes) % 256 == 0 or idx == len(ordered) - 1:
            accepted_np = np.array(accepted_phashes, dtype=np.uint64)
        else:
            # Check trailing tail directly in Python if not yet packed into accepted_np
            tail_start = (len(accepted_phashes) // 256) * 256
            tail = accepted_phashes[tail_start:-1]
            if any((ph_int ^ prev).bit_count() <= phash_threshold for prev in tail):
                seen_sha.remove(sha)
                accepted_phashes.pop()
                dropped_phash += 1
                continue

        kept.append(row)

    stats = {
        "input_rows": len(rows),
        "kept_rows": len(kept),
        "dropped_sha256": dropped_sha,
        "dropped_phash_near_dups": dropped_phash,
    }
    return kept, stats


def assign_genimage_splits(
    audit_csv: Path,
    seen_generators: set[str],
    unseen_generators: set[str],
    val_ratio: float = 0.15,
    max_train_per_gen_class: int | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Assign train / val / test_seen / test_unseen from a GenImage raw audit CSV."""
    with open(audit_csv, "r", newline="", encoding="utf-8") as f:
        raw_rows = list(csv.DictReader(f))

    rng = random.Random(seed)
    train_pool: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    assigned: list[dict[str, Any]] = []

    for row in raw_rows:
        # In multi_gen audit, real rows have generator_family="real_<GEN>" and orig_path starts with "<GEN>/"
        rel_gen = row["rel_path"].split("/")[0]
        row["generator_family"] = rel_gen
        orig_split = row["orig_split"].lower()

        if rel_gen in seen_generators:
            if orig_split == "train":
                train_pool[(rel_gen, int(row["label"]))].append(row)
            elif orig_split == "test":
                row["split"] = "test_seen"
                assigned.append(row)
        elif rel_gen in unseen_generators:
            if orig_split == "test":
                row["split"] = "test_unseen"
                assigned.append(row)

    for (_, _), bucket in sorted(train_pool.items()):
        bucket_copy = list(bucket)
        rng.shuffle(bucket_copy)
        if max_train_per_gen_class is not None:
            bucket_copy = bucket_copy[:max_train_per_gen_class]
        n_val = max(1, int(round(len(bucket_copy) * val_ratio)))
        for idx, r in enumerate(bucket_copy):
            r["split"] = "val" if idx < n_val else "train"
            assigned.append(r)

    return assigned


def normalize_and_materialize(
    rows: list[dict[str, Any]],
    out_root: Path,
    jpeg_quality: int | None = 90,
) -> list[dict[str, Any]]:
    """Optionally re-encode all images to consistent JPEG quality to remove format shortcuts."""
    if jpeg_quality is None:
        return rows

    out_root.mkdir(parents=True, exist_ok=True)
    updated: list[dict[str, Any]] = []

    for idx, row in enumerate(rows):
        src = Path(row["abs_path"])
        split = row["split"]
        gen = row["generator_family"]
        cls_name = "1_fake" if int(row["label"]) == 1 else "0_real"
        dst_dir = out_root / split / gen / cls_name
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / f"{idx:06d}_{src.stem}.jpg"

        if not dst.exists():
            with Image.open(src) as img:
                rgb = img.convert("RGB")
                rgb.save(dst, format="JPEG", quality=jpeg_quality, subsampling=0)

        new_row = dict(row)
        new_row["abs_path"] = str(dst.resolve())
        new_row["rel_path"] = str(dst.relative_to(out_root)).replace("\\", "/")
        new_row["file_size_bytes"] = dst.stat().st_size
        new_row["sha256"] = hashlib.sha256(dst.read_bytes()).hexdigest()
        new_row["format"] = "JPEG"
        new_row["est_jpeg_quality"] = jpeg_quality
        new_row["image_id"] = f"{split}_{gen}_{idx:06d}"
        updated.append(new_row)

        if (idx + 1) % 2000 == 0 or idx + 1 == len(rows):
            print(f"  Normalized {idx + 1}/{len(rows)} images (JPEG Q={jpeg_quality})", flush=True)

    return updated


def write_frozen_manifest(rows: list[dict[str, Any]], manifest_path: Path, dedup_stats: dict[str, Any]) -> None:
    """Write frozen split manifest CSV plus SHA-256 checksum and split summary."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_id", "rel_path", "abs_path", "label", "source_dataset",
        "generator_family", "split", "width", "height", "format",
        "color_mode", "est_jpeg_quality", "file_size_bytes", "sha256", "phash",
    ]
    rows_sorted = sorted(rows, key=lambda r: (r["split"], r["generator_family"], int(r["label"]), r["rel_path"]))
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, r in enumerate(rows_sorted):
            if "image_id" not in r or not r["image_id"]:
                r["image_id"] = f"img_{idx:06d}"
            writer.writerow({k: r.get(k, "") for k in fieldnames})

    sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    (manifest_path.with_suffix(".sha256")).write_text(f"{sha}  {manifest_path.name}\n", encoding="utf-8")

    counts = Counter((r["split"], r["generator_family"], int(r["label"])) for r in rows_sorted)
    summary = {
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha,
        "deduplication": dedup_stats,
        "split_counts": {f"{s} | {g} | label={l}": c for (s, g, l), c in sorted(counts.items())},
    }
    manifest_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Manifest frozen -> {manifest_path} (SHA256={sha[:16]}...)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare clean deduplicated MediaTrace manifest")
    parser.add_argument("--audit-csv", type=Path, required=True)
    parser.add_argument("--mode", choices=["genimage", "local_flat"], default="genimage")
    parser.add_argument("--seen-generators", nargs="+", default=["ADM", "BigGAN", "Midjourney", "stable_diffusion_v_1_4"])
    parser.add_argument("--unseen-generators", nargs="+", default=["stable_diffusion_v_1_5", "VQDM", "wukong", "glide"])
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--max-train-per-gen-class", type=int, default=1200)
    parser.add_argument("--phash-threshold", type=int, default=5)
    parser.add_argument("--normalize-dir", type=Path, default=None)
    parser.add_argument("--jpeg-quality", type=int, default=90)
    parser.add_argument("--out-manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "genimage":
        rows = assign_genimage_splits(
            args.audit_csv,
            seen_generators=set(args.seen_generators),
            unseen_generators=set(args.unseen_generators),
            val_ratio=args.val_ratio,
            max_train_per_gen_class=args.max_train_per_gen_class,
            seed=args.seed,
        )
    else:
        with open(args.audit_csv, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        split_map = {"train": "train", "val": "val", "test": "test_seen"}
        for r in rows:
            r["split"] = split_map.get(r["orig_split"].lower(), r["orig_split"].lower())

    clean_rows, dedup_stats = deduplicate_rows(rows, phash_threshold=args.phash_threshold)
    print(f"Deduplication summary: {dedup_stats}", flush=True)

    if args.normalize_dir is not None:
        clean_rows = normalize_and_materialize(clean_rows, args.normalize_dir, jpeg_quality=args.jpeg_quality)

    write_frozen_manifest(clean_rows, args.out_manifest, dedup_stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
