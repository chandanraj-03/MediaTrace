"""Import the locally trained Option B multidomain expert and calibrate on its face validation logs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from models.human_expert import HumanExpert
from training.evaluate import compute_classification_metrics, fit_temperature, fit_youden_threshold, sigmoid


def face_logits(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(newline='', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['generator_family'] == 'local_face_dataset']
    y = np.array([int(r['label']) for r in rows])
    logits = np.array([float(r['logit']) for r in rows])
    if set(y) != {0, 1}:
        raise ValueError(f'Both classes required in {path}')
    return y, logits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Root of the original Option B project')
    args = parser.parse_args()
    source = args.source/'checkpoints/mediatrace_multidomain_robust_seed_42.pt'
    run = args.source/'experiments/mediatrace_multidomain_robust/seed_42'
    # Strict compatibility check before copying anything; no unsafe unpickling.
    HumanExpert.from_checkpoint(source, torch.device('cpu'))
    y, logits = face_logits(run/'predictions_val.csv')
    test_y, test_logits = face_logits(run/'predictions_test_face.csv')
    threshold = fit_youden_threshold(y, sigmoid(logits))
    temperature = fit_temperature(logits, y)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    target = ROOT/'checkpoints/mediatrace_human_expert.pt'
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        raise FileExistsError(f'Refusing to overwrite a different checkpoint: {target}')
    target.parent.mkdir(exist_ok=True)
    if not target.exists():
        shutil.copyfile(source, target)
    profile = {
        'checkpoint': target.name, 'checkpoint_sha256': digest,
        'source_experiment': 'mediatrace_multidomain_robust/seed_42',
        'source_validation_sha256': hashlib.sha256((run/'predictions_val.csv').read_bytes()).hexdigest(),
        'source_test_sha256': hashlib.sha256((run/'predictions_test_face.csv').read_bytes()).hexdigest(),
        'validation_domain': 'local_face_dataset', 'val_threshold': threshold, 'temperature': temperature,
        'val': compute_classification_metrics(y, sigmoid(logits), threshold),
        'test_face': compute_classification_metrics(test_y, sigmoid(test_logits), threshold),
        'test_face_original_threshold': compute_classification_metrics(test_y, sigmoid(test_logits), 0.34),
        'limitations': 'Metrics recomputed from saved Option B prediction logs, not a fresh test on the absent face images. No video validation.'
    }
    out = ROOT/'reports/human_expert_profile.json'
    out.write_text(json.dumps(profile, indent=2), encoding='utf-8')
    print(json.dumps(profile, indent=2), flush=True)


if __name__ == '__main__':
    main()
