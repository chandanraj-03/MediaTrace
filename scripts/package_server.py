"""Create a local, allow-listed server training archive including the initialization checkpoint."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main():
    files = [
        "SERVER_TRAINING.md", "pyproject.toml", "uv.lock",
        "scripts/smoke_adaptation.py", "tests/test_adaptation.py",
        "training/__init__.py", "training/adaptation.py", "training/engine.py",
        "training/evaluate.py", "training/finetune_human.py", "training/train_video.py",
        "datasets/manifests/genimage_clean_manifest.csv", "datasets/manifests/genimage_clean_manifest.sha256",
        "datasets/manifests/genimage_clean_verified_audit.csv",
        "datasets/manifests/multidomain_manifest.csv", "datasets/manifests/multidomain_manifest.sha256",
        "checkpoints/exp7_option_c_stage2_seed42.pt",
    ]
    for folder in ("preprocessing", "models"):
        files.extend(p.relative_to(ROOT).as_posix() for p in sorted((ROOT / folder).glob("*.py")))
    target = ROOT / "experiments/runs/mediatrace_server.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".zip.tmp")
    with ZipFile(tmp, "w") as archive:
        for item in files:
            archive.write(ROOT / item, item, compress_type=ZIP_STORED if item.endswith(".pt") else ZIP_DEFLATED)
    with ZipFile(tmp) as archive:
        if archive.testzip() is not None or set(archive.namelist()) != set(files):
            raise ValueError("Archive integrity check failed")
    tmp.replace(target)
    print(f"Verified {len(files)} files, {target.stat().st_size:,} bytes: {target}")


if __name__ == "__main__":
    main()
