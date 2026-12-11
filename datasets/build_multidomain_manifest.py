"""Combine clean GenImage manifest and deduplicated local Dataset face manifest."""

from __future__ import annotations

import csv
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prepare_splits import deduplicate_rows, write_frozen_manifest


def main() -> int:
    gen_rows = list(csv.DictReader(open(ROOT / "datasets/manifests/genimage_clean_manifest.csv", encoding="utf-8")))
    face_rows = list(csv.DictReader(open(ROOT / "datasets/manifests/local_face_sample_manifest.csv", encoding="utf-8")))

    combined: list[dict] = []
    for r in gen_rows:
        combined.append(r)

    # Keep Dataset/Test strictly as held-out face test split ('test_face'), balance val at 720/class
    rng = random.Random(42)
    face_val_0 = [r for r in face_rows if r["split"] == "val" and r["label"] == "0"]
    face_val_1 = [r for r in face_rows if r["split"] == "val" and r["label"] == "1"]
    rng.shuffle(face_val_0)
    rng.shuffle(face_val_1)
    selected_face_val = face_val_0[:720] + face_val_1[:720]

    for r in face_rows:
        if r["split"] == "train":
            r["generator_family"] = "local_face_dataset"
            combined.append(r)
        elif r["split"] == "test_seen":
            r["split"] = "test_face"
            r["generator_family"] = "local_face_dataset"
            combined.append(r)

    for r in selected_face_val:
        r["generator_family"] = "local_face_dataset"
        combined.append(r)

    clean_rows, dedup_stats = deduplicate_rows(
        combined,
        phash_threshold=5,
        split_priority={"test_unseen": 0, "test_seen": 1, "test_face": 2, "val": 3, "train": 4},
    )
    print("Multidomain dedup:", dedup_stats, flush=True)
    out_manifest = ROOT / "datasets/manifests/multidomain_manifest.csv"
    write_frozen_manifest(clean_rows, out_manifest, dedup_stats)
    print("Counts:", Counter((r["split"], r["label"]) for r in clean_rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
