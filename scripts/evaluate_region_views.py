"""Compare the deployed center checkpoint with region-aware inference on frozen splits."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from models.fusion_model import MediaTraceModel
from preprocessing.dataset import load_manifest_rows
from preprocessing.image_preprocessing import load_rgb_image_stripped
from preprocessing.region_views import RegionSampler, aggregate_region_logits
from training.evaluate import compute_classification_metrics, fit_temperature, fit_youden_threshold, sigmoid


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=ROOT/'checkpoints/exp7_option_c_stage2_seed42.pt')
    p.add_argument('--manifest', type=Path, default=ROOT/'datasets/manifests/genimage_clean_manifest.csv')
    p.add_argument('--data-root', type=Path, default=ROOT/'datasets/processed/genimage_clean')
    p.add_argument('--face-cascade', type=Path)
    p.add_argument('--per-class-generator', type=int, default=0, help='0 = all; otherwise deterministic sample per class/generator/split')
    p.add_argument('--out', type=Path, default=ROOT/'reports/region_evaluation.json')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--baseline-threshold', type=float, default=0.08756)
    args = p.parse_args()
    torch.set_num_threads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MediaTraceModel(pretrained=False)
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True)['model_state_dict'])
    model.to(device).eval()
    sampler = RegionSampler(args.face_cascade)
    groups = defaultdict(list)
    checksum = args.manifest.with_suffix('.sha256')
    for row in load_manifest_rows(args.manifest, sha256_file=checksum):
        if row['split'] in ('val', 'test_seen', 'test_unseen', 'test_face'):
            groups[(row['split'], row['generator_family'], row['label'])].append(row)
    rng = random.Random(42)
    selected = defaultdict(list)
    for (split, _, _), rows in sorted(groups.items()):
        rng.shuffle(rows)
        selected[split].extend(rows[:args.per_class_generator] if args.per_class_generator else rows)
    if 'val' not in selected:
        raise ValueError('A labeled validation split is required.')

    results = {}
    for split, rows in selected.items():
        records = []
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i:i+args.batch_size]
            views = [sampler(load_rgb_image_stripped(args.data_root/r['rel_path'])[0]) for r in batch]
            flat = [v for group in views for v in group]
            logits = []
            with torch.inference_mode():
                for j in range(0, len(flat), args.batch_size):
                    chunk = flat[j:j+args.batch_size]
                    sp = torch.stack([v.spatial for v in chunk]).to(device)
                    fq = torch.stack([v.frequency for v in chunk]).to(device)
                    logits.extend(model(sp, fq).flatten().cpu().tolist())
            pos = 0
            for row, group in zip(batch, views):
                ls = np.array(logits[pos:pos+len(group)])
                names = [v.name for v in group]
                records.append((int(row['label']), float(ls[0]), aggregate_region_logits(ls, names, 1.0)))
                pos += len(group)
            if i % (args.batch_size*10) == 0:
                print(f'{split}: {min(i+len(batch), len(rows))}/{len(rows)}', flush=True)
        results[split] = np.array(records)

    val_y, val_center, val_local = results['val'].T
    if len(np.unique(val_y)) != 2:
        raise ValueError('Validation split must contain both classes.')
    # Fixed 50/50 blend; select threshold and temperature on validation only.
    val_logits = 0.5*val_center+0.5*val_local
    threshold = fit_youden_threshold(val_y.astype(int), sigmoid(val_logits))
    temperature = fit_temperature(val_logits, val_y)
    report = {
        'checkpoint': args.checkpoint.name,
        'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        'manifest': args.manifest.name,
        'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        'face_cascade_sha256': hashlib.sha256(args.face_cascade.read_bytes()).hexdigest() if args.face_cascade else None,
        'per_class_generator': args.per_class_generator,
        'local_weight': 0.5, 'val_threshold': threshold, 'temperature': temperature,
        'splits': {},
    }
    for split, values in results.items():
        y, center, local = values.T
        report['splits'][split] = {
            'center': compute_classification_metrics(y.astype(int), sigmoid(center), args.baseline_threshold),
            'region': compute_classification_metrics(y.astype(int), sigmoid(0.5*center+0.5*local), threshold),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
