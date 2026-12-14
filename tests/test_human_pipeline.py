"""Focused regression coverage for human-specialist and regional inference."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from explainability.pipeline import ExplainabilityPipeline
from models.fusion_model import MediaTraceModel
from models.human_expert import HumanExpert, human_expert_transform
from preprocessing.region_views import RegionSampler, aggregate_region_logits
from preprocessing.video_preprocessing import SampledFrame
from training.finetune_human import load_multidomain


def test_portrait_regions_and_no_fake_padding() -> None:
    image = Image.new('RGB', (400, 900))
    views = RegionSampler()(image)
    assert len(views) == 5
    assert views[1].box[1] < views[-1].box[1]
    for view in views:
        assert view.spatial.shape == view.frequency.shape == (3, 224, 224)
    assert len(RegionSampler()(Image.new('RGB', (128, 200)))) == 1
    assert aggregate_region_logits(np.array([-2, 4, 4]), ['center_context', 'region_1', 'region_2']) == 1


def test_human_expert_modes_and_unvalidated_video(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image = Image.new('RGB', (256, 300), (100, 150, 200))
    model = HumanExpert()
    expert_ckpt = tmp_path/'human.pt'
    torch.save({'model_state_dict': model.state_dict()}, expert_ckpt)
    profile = tmp_path/'profile.json'
    profile.write_text(json.dumps({'checkpoint_sha256': hashlib.sha256(expert_ckpt.read_bytes()).hexdigest(),
                                  'val_threshold': 0.01, 'temperature': 2.0}))
    ckpt = tmp_path/'general.pt'
    torch.save({'model_state_dict': MediaTraceModel(pretrained=False).state_dict()}, ckpt)
    pipe = ExplainabilityPipeline(ckpt, device=torch.device('cpu'), human_ckpt_path=expert_ckpt, human_profile=profile)
    sp, rgb = human_expert_transform(image)
    assert sp.shape == rgb.shape == (3, 224, 224)
    assert 0 <= float(rgb.min()) <= float(rgb.max()) <= 1
    # Test decision routing without repeatedly running the expensive explainability hooks.
    monkeypatch.setattr(pipe, '_build_visuals_and_caveats', lambda *a, **kw: ({}, list(kw.get('extra_caveats', ()))))
    monkeypatch.setattr(pipe, '_run_batched_logits', lambda sp, fq: np.full(sp.shape[0], -3.0))
    monkeypatch.setattr(pipe, '_human_logits', lambda images: np.full(len(images), 1.0))
    result = pipe.analyze_image(image, 'human')
    assert result['prediction'] == 'AI-GENERATED'
    assert result['secondary_assessment']['prediction'] == 'REAL'
    assert result['active_branches'] == ['cnn', 'frequency']
    video = pipe.analyze_video_frames([SampledFrame(0, 0.0, image), SampledFrame(1, 1.0, image)], 'auto', 'human')
    assert video['aggregation_method'] == 'mean_logit+human'
    assert 'unvalidated' in video['calibration_scope']
    assert len(video['frame_results']) == 2


def test_multidomain_missing_files_error(tmp_path: Path) -> None:
    manifest = tmp_path/'m.csv'
    manifest.write_text('image_id,rel_path,label,source_dataset,generator_family,split\n1,missing.jpg,0,local_dataset,local_face_dataset,train\n')
    with pytest.raises(FileNotFoundError, match='manifest files missing'):
        load_multidomain(manifest, tmp_path, tmp_path)
