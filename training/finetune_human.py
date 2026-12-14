"""Adapt Option C to human media while replaying general training examples.

The original benchmark/checkpoint are not modified. Requires actual labeled face
files and a manifest with disjoint train/val/test_face splits. Run on a 6 GB GPU
with micro-batch 4 and effective batch 32.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from models.fusion_model import MediaTraceModel
from preprocessing.dataset import MediaTraceDataset, load_manifest_rows
from preprocessing.image_preprocessing import DualStreamTransform, apply_jpeg_compression, apply_resize_perturbation
from training.engine import set_global_seed
from training.adaptation import SplitGuard, adapt, add_options, digest


def load_multidomain(manifest: Path, human_root: Path, genimage_root: Path, verify=False, human_only=False) -> list[dict]:
    rows = load_manifest_rows(manifest, sha256_file=manifest.with_suffix('.sha256'))
    if human_only:
        for row in rows:
            row["domain"] = "human"
        general = ROOT / "datasets/manifests/genimage_clean_manifest.csv"
        rows.extend(load_manifest_rows(general, sha256_file=general.with_suffix(".sha256")))
    # Original frozen split rows have pre-encoding hashes. Match the audited JPEG bytes.
    processed = {}
    if human_only or manifest.resolve() == (ROOT / "datasets/manifests/multidomain_manifest.csv").resolve():
        with (ROOT / "datasets/manifests/genimage_clean_verified_audit.csv").open(newline="", encoding="utf-8") as f:
            processed = {r["rel_path"]: r["sha256"] for r in csv.DictReader(f)}
    guard = SplitGuard(verify)
    missing = []
    for i, row in enumerate(rows):
        domain = (row.get('domain') or '').strip().lower()
        if not domain:
            domain = 'human' if (row.get('source_dataset') == 'local_dataset' or
                                 row.get('generator_family') == 'local_face_dataset') else 'general'
        if domain not in {'general', 'human'} or row['label'] not in {'0', '1'}:
            raise ValueError(f'Invalid domain or binary label in row {i + 2}')
        root = human_root if domain == 'human' else genimage_root
        path = (root / row['rel_path']).resolve()
        if not path.is_file():
            missing.append(str(path))
            continue
        expected = row.get('sha256')
        if domain == 'general' and processed:
            expected = processed[row['rel_path']]
        guard.check(path, row['split'], expected, group_id=row.get('group_id'),
                    identity_id=row.get('identity_id'), source_id=row.get('source_id'))
        row.update(rel_path=str(path), domain=domain, image_id=row.get('image_id') or str(i),
                   generator_family=row.get('generator_family') or 'unknown')
    if missing:
        raise FileNotFoundError(f'{len(missing)} manifest files missing; first missing: {missing[0]}. Restore files or supply a matching manifest.')
    for domain in ('human', 'general'):
        for split in ('train', 'val'):
            if {r['label'] for r in rows if r['split'] == split and r['domain'] == domain} != {'0', '1'}:
                raise ValueError(f'{domain} {split} requires both classes.')
    if {r['label'] for r in rows if r['domain'] == 'human' and r['split'].startswith('test')} != {'0', '1'}:
        raise ValueError('A held-out human test split is required.')
    return rows


def stress_image(image, _index):
    return apply_jpeg_compression(apply_resize_perturbation(image, 0.75), 70)


def robust_augment(image, _index):
    # Identical stochastic policy for both labels and domains; FFT sees the perturbed pixels.
    if torch.rand(1).item() < 0.35:
        image = apply_resize_perturbation(image, float(torch.empty(1).uniform_(0.55, 1.0).item()))
    if torch.rand(1).item() < 0.5:
        image = apply_jpeg_compression(image, int(torch.randint(55, 96, (1,)).item()))
    return image


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--human-root', type=Path, required=True)
    p.add_argument('--genimage-root', type=Path, default=ROOT/'datasets/processed/genimage_clean')
    source = p.add_mutually_exclusive_group()
    source.add_argument('--human-manifest', type=Path, help='Only human rows; replay the frozen GenImage data automatically')
    source.add_argument('--manifest', type=Path, default=ROOT/'datasets/manifests/multidomain_manifest.csv')
    p.add_argument('--init-ckpt', type=Path, default=ROOT/'checkpoints/exp7_option_c_stage2_seed42.pt')
    p.add_argument('--out-ckpt', type=Path, default=ROOT/'checkpoints/option_c_human_adapted.pt')
    p.add_argument('--run-dir', type=Path, default=ROOT/'experiments/runs/option_c_human_adapted')
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--epochs-head', type=int, default=2)
    p.add_argument('--epochs-finetune', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--grad-accum', type=int)
    p.add_argument('--branch-dropout', type=float, default=0.15)
    add_options(p)
    args = p.parse_args()
    if args.grad_accum is None:
        args.grad_accum = max(1, 32 // max(1, args.batch_size))
    args.metrics_out = args.run_dir / 'metrics.json'
    rows = load_multidomain(args.human_manifest or args.manifest, args.human_root, args.genimage_root,
                            args.verify_files, human_only=args.human_manifest is not None)
    fingerprint = digest(args.human_manifest or args.manifest)
    if args.human_manifest:
        fingerprint += ":" + digest(ROOT / "datasets/manifests/genimage_clean_manifest.csv")
    set_global_seed(args.seed)
    train = [r for r in rows if r['split'] == 'train']
    counts = Counter((r['domain'], r['label']) for r in train)
    for row in train:
        row['sample_weight'] = len(train) / (len(counts) * counts[row['domain'], row['label']])
    train_ds = MediaTraceDataset(train, Path('.'), DualStreamTransform(is_train=True, align_crops=True), robust_augment)
    evaluations = {}
    for split, domain in sorted({(r['split'], r['domain']) for r in rows if r['split'] != 'train'}):
        selected = [r for r in rows if r['split'] == split and r['domain'] == domain]
        evaluations[f'{split}_{domain}'] = tuple(
            MediaTraceDataset(selected, Path('.'), DualStreamTransform(), fn) for fn in (None, stress_image)
        )
    model = MediaTraceModel(pretrained=False, use_gradient_checkpointing=args.checkpointing,
                            branch_dropout=args.branch_dropout)
    model.load_state_dict(torch.load(args.init_ckpt, map_location='cpu', weights_only=True)['model_state_dict'])
    stages = [('stage1_frozen', args.epochs_head, 2e-4), ('stage2_unfreeze', args.epochs_finetune, 1e-5)]
    adapt(args, model, train_ds, evaluations, stages, fingerprint)


if __name__ == '__main__':
    main()
