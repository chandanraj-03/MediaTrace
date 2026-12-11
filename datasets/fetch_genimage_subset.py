"""Stream a balanced multi-generator subset from nebula/GenImage-arrow over HTTPS.

Saves raw original image bytes (preserving original extensions/formats) into:
  datasets/raw/genimage_subset/<generator>/<train|test>/<0_real|1_fake>/

Seen generators (train + test_seen):
  ADM, BigGAN, Midjourney, stable_diffusion_v_1_4
Unseen held-out generators (test_unseen only):
  stable_diffusion_v_1_5, VQDM, wukong, glide
"""

from __future__ import annotations

import argparse
import io
import json
import urllib.request
from pathlib import Path
from typing import Any

import pyarrow as pa
from PIL import Image

REPO_ID = "nebula/GenImage-arrow"
SEEN_GENERATORS = ["ADM", "BigGAN", "Midjourney", "stable_diffusion_v_1_4"]
UNSEEN_GENERATORS = ["stable_diffusion_v_1_5", "VQDM", "wukong", "glide"]
HEADERS = {"User-Agent": "MediaTrace-Research-Client/1.0"}


def list_arrow_shards(split: str, generator: str) -> list[str]:
    """List sorted .arrow filenames for a generator split on Hugging Face."""
    api_url = f"https://huggingface.co/api/datasets/{REPO_ID}/tree/main/data/{split}/{generator}"
    req = urllib.request.Request(api_url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    return sorted(
        item["path"].split("/")[-1]
        for item in items
        if item.get("path", "").endswith(".arrow")
    )


def _probed_shard_order(shards: list[str]) -> list[str]:
    """Interleave start, end, and middle shards so single-class blocks are found fast."""
    n = len(shards)
    if n <= 2:
        return list(shards)
    order: list[int] = []
    seen: set[int] = set()
    candidates = [0, n - 1, n // 2, n // 4, (3 * n) // 4]
    for idx in candidates:
        if 0 <= idx < n and idx not in seen:
            order.append(idx)
            seen.add(idx)
    for idx in range(n):
        if idx not in seen:
            order.append(idx)
            seen.add(idx)
    return [shards[i] for i in order]


def _save_row_bytes(raw_bytes: bytes, orig_path: str, out_dir: Path, idx: int) -> str | None:
    """Validate image header and persist raw bytes with original extension."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").lower()
        ext = Path(orig_path).suffix.lower() or (f".{fmt}" if fmt else ".jpg")
        safe_stem = Path(orig_path).stem.replace(" ", "_")
        out_file = out_dir / f"{idx:05d}_{safe_stem}{ext}"
        out_file.write_bytes(raw_bytes)
        return out_file.name
    except Exception:
        return None


def stream_target_label(
    split: str,
    generator: str,
    shards: list[str],
    out_root: Path,
    target_label: int,
    need_count: int,
    records: list[dict[str, Any]],
) -> int:
    """Stream PyArrow IPC batches for one label (0 or 1), probing shards quickly."""
    sub_name = "0_real" if target_label == 0 else "1_fake"
    out_dir = out_root / generator / split / sub_name
    out_dir.mkdir(parents=True, exist_ok=True)

    existing_files = list(out_dir.glob("*"))
    got = len(existing_files)
    if got >= need_count:
        return got

    # Track stems already present to avoid duplicates on resume
    seen_stems = {p.stem.split("_", 1)[1] if "_" in p.stem else p.stem for p in existing_files}

    for shard in shards:
        if got >= need_count:
            break
        url = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main/data/{split}/{generator}/{shard}"
        for attempt in range(3):
            print(f"  [{generator}/{split}/{sub_name}] streaming {shard} ({got}/{need_count}) [attempt {attempt + 1}]", flush=True)
            req = urllib.request.Request(url, headers=HEADERS)
            empty_streak = 0
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    reader = pa.ipc.open_stream(resp)
                    for batch in reader:
                        labels = batch.column("label").to_pylist()
                        paths = batch.column("image_path").to_pylist()
                        imgs = batch.column("image").to_pylist()

                        matched_in_batch = False
                        for lbl, orig_p, raw_b in zip(labels, paths, imgs):
                            if lbl != target_label:
                                continue
                            stem = Path(orig_p).stem.replace(" ", "_")
                            if stem in seen_stems:
                                continue
                            saved = _save_row_bytes(raw_b, orig_p, out_dir, got)
                            if saved:
                                seen_stems.add(stem)
                                records.append({
                                    "generator": generator, "split": split, "label": target_label,
                                    "orig_image_path": orig_p, "saved_file": saved, "shard": shard,
                                })
                                got += 1
                                matched_in_batch = True
                                if got >= need_count:
                                    break

                        if got >= need_count:
                            break
                        empty_streak = 0 if matched_in_batch else (empty_streak + 1)
                        if len(shards) >= 5 and empty_streak >= 20:
                            break
                break
            except Exception as exc:
                print(f"  [{generator}/{split}/{sub_name}] stream error ({exc}), retrying...", flush=True)
                if attempt == 2:
                    raise

    return got


def fetch_split_balanced(
    split: str,
    generator: str,
    per_class: int,
    out_root: Path,
    records: list[dict[str, Any]],
) -> None:
    """Fetch balanced real and fake samples for one generator split."""
    shards = list_arrow_shards(split, generator)
    probed_real = _probed_shard_order(shards)
    probed_fake = _probed_shard_order(list(reversed(shards)))

    r = stream_target_label(split, generator, probed_real, out_root, 0, per_class, records)
    f = stream_target_label(split, generator, probed_fake, out_root, 1, per_class, records)
    print(f"  [{generator}/{split}] complete: real={r}, fake={f}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch compact multi-generator GenImage subset")
    parser.add_argument("--out-root", type=Path, default=Path("datasets/raw/genimage_subset"))
    parser.add_argument("--train-per-class", type=int, default=1200)
    parser.add_argument("--test-per-class", type=int, default=250)
    args = parser.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    print("=== Fetching Seen Generators (Train + Test) ===", flush=True)
    for gen in SEEN_GENERATORS:
        fetch_split_balanced("train", gen, args.train_per_class, args.out_root, records)
        fetch_split_balanced("test", gen, args.test_per_class, args.out_root, records)

    print("=== Fetching Unseen Held-Out Generators (Test Only) ===", flush=True)
    for gen in UNSEEN_GENERATORS:
        fetch_split_balanced("test", gen, args.test_per_class, args.out_root, records)

    log_path = args.out_root / "fetch_metadata.json"
    log_path.write_text(json.dumps({
        "repo_id": REPO_ID,
        "seen_generators": SEEN_GENERATORS,
        "unseen_generators": UNSEEN_GENERATORS,
        "new_records_saved": len(records),
    }, indent=2), encoding="utf-8")
    print(f"Finished GenImage subset fetch under {args.out_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
