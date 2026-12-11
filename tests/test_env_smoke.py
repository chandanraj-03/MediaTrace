"""Phase 1 smoke tests for configs, folder structure, and dataset manifest presence."""

from __future__ import annotations

import hashlib
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent.parent


def test_required_directories_exist() -> None:
    for rel in [
        "configs",
        "datasets/manifests",
        "datasets/processed/genimage_clean",
        "preprocessing",
        "models",
        "training",
        "explainability",
        "api",
        "frontend",
        "experiments",
        "checkpoints",
        "reports",
        "scripts",
    ]:
        assert (ROOT / rel).is_dir(), f"Missing required directory: {rel}"


def test_configs_parse_cleanly() -> None:
    for cfg in ["benchmark_spec.yaml", "preprocessing.yaml", "branches.yaml", "experiments.yaml"]:
        path = ROOT / "configs" / cfg
        assert path.is_file(), f"Missing config: {cfg}"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0


def test_pasted_manifest_checksum_matches() -> None:
    spec = yaml.safe_load((ROOT / "configs" / "benchmark_spec.yaml").read_text(encoding="utf-8"))
    manifest = ROOT / spec["manifest_csv"]
    sha_file = ROOT / spec["manifest_sha256"]
    assert manifest.is_file()
    assert sha_file.is_file()
    expected = sha_file.read_text(encoding="utf-8").strip().split()[0]
    actual = hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert actual == expected
